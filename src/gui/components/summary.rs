// Top-left active-function card & bottom metric cards
use crate::gui::app::MetaHeuristicsApp;
use crate::gui::components::{algo_color, ThemePalette};
use eframe::egui::{self, RichText, Rounding, Stroke};

pub fn show_top_card(ui: &mut egui::Ui, app: &MetaHeuristicsApp, palette: &ThemePalette, height: f32)
{
    let frame = egui::Frame::none()
        .fill(palette.contrast_bg)
        .rounding(Rounding::ZERO)
        .inner_margin(egui::Margin::same(18.0));

    let inner_w = (ui.available_width() - 36.0).max(160.0);
    let inner_h = (height - 36.0).max(200.0);

    frame.show(ui, |ui|
    {
        ui.set_min_size(egui::vec2(inner_w, inner_h));
        ui.set_max_width(inner_w);

        ui.label(RichText::new("Active Function").size(16.0).strong().color(palette.contrast_text));
        ui.add_space(12.0);

        let Some(key) = app.current_func_key() else
        {
            ui.label(RichText::new("No active results yet.").color(palette.contrast_muted));
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!("Suite: {}", app.selected_suite.label()))
                    .color(palette.contrast_muted),
            );
            ui.label(
                RichText::new(format!("Selected: {} functions, {} algos", app.selected_funcs.len(), app.selected_algos.len()))
                    .color(palette.contrast_muted),
            );
            return;
        };

        let Some(res) = app.results.get(&key) else { return; };

        let leader = res
            .best_scores
            .iter()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(&algo, &score)| (algo, score));

        egui::Grid::new("summary_info_grid").num_columns(2).spacing([10.0, 10.0]).show(ui, |ui|
        {
            ui.label(RichText::new("Function").color(palette.contrast_muted));
            ui.label(RichText::new(&res.name).strong().color(palette.contrast_text));
            ui.end_row();

            ui.label(RichText::new("Optimum (f*)").color(palette.contrast_muted));
            ui.label(RichText::new(format!("{:.4}", res.optimum)).strong().color(palette.contrast_text));
            ui.end_row();

            ui.label(RichText::new("Pop / Iter").color(palette.contrast_muted));
            ui.label(RichText::new(format!("{} / {}", app.pop_size, app.max_iter)).color(palette.contrast_text));
            ui.end_row();

            if let Some((algo, score)) = leader
            {
                let err = (score - res.optimum).max(0.0);

                ui.label(RichText::new("Leader").color(palette.contrast_muted));
                ui.label(RichText::new(algo.label()).strong().color(algo_color(algo)));
                ui.end_row();

                ui.label(RichText::new("Best Score").color(palette.contrast_muted));
                ui.label(RichText::new(format!("{:.6e}", score)).strong().color(palette.contrast_text));
                ui.end_row();

                ui.label(RichText::new("Error").color(palette.contrast_muted));
                ui.label(RichText::new(format!("{:.3e}", err)).color(palette.contrast_text));
                ui.end_row();
            }

            ui.label(RichText::new("Status").color(palette.contrast_muted));
            ui.label(RichText::new(&app.status_text).color(palette.contrast_text));
            ui.end_row();
        });
    });
}

pub fn show_bottom_row(ui: &mut egui::Ui, app: &MetaHeuristicsApp, palette: &ThemePalette, height: f32)
{
    let total_w = ui.available_width();
    let gap     = 14.0;
    let card_w  = ((total_w - gap * 2.0) / 3.0).max(160.0);

    ui.spacing_mut().item_spacing.x = gap;
    ui.horizontal(|ui|
    {
        // Card 1: Score Table
        card_frame(ui, palette, card_w, height, "Leaderboard", |ui|
        {
            let Some(key) = app.current_func_key() else
            {
                ui.label(RichText::new("Waiting for run data...").color(palette.muted));
                return;
            };
            let Some(res) = app.results.get(&key) else { return; };

            let mut rows: Vec<_> = res.best_scores.iter().map(|(&a, &s)| (a, s)).collect();
            rows.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            egui::Grid::new("leaderboard_grid").striped(true).num_columns(3).spacing([12.0, 4.0]).show(ui, |ui|
            {
                ui.label(RichText::new("Algo").strong().color(palette.muted));
                ui.label(RichText::new("Best").strong().color(palette.muted));
                ui.label(RichText::new("Error").strong().color(palette.muted));
                ui.end_row();

                for (algo, score) in rows
                {
                    ui.label(RichText::new(algo.label()).strong().color(algo_color(algo)));
                    ui.label(RichText::new(format!("{:.4e}", score)).color(palette.text));
                    ui.label(RichText::new(format!("{:.2e}", (score - res.optimum).max(0.0))).color(palette.muted));
                    ui.end_row();
                }
            });
        });

        // Card 2: Execution Timings
        card_frame(ui, palette, card_w, height, "Wall Time", |ui|
        {
            let Some(key) = app.current_func_key() else
            {
                ui.label(RichText::new("Timings appear after each run.").color(palette.muted));
                return;
            };
            let Some(res) = app.results.get(&key) else { return; };

            let max_secs = res
                .timings
                .values()
                .map(|d| d.as_secs_f32())
                .fold(0.001_f32, f32::max);

            for (&algo, dur) in &res.timings
            {
                let frac = (dur.as_secs_f32() / max_secs).clamp(0.0, 1.0);
                ui.horizontal(|ui|
                {
                    ui.label(RichText::new(format!("{:<6}", algo.label())).color(algo_color(algo)));

                    let bar_h = 18.0;
                    let bar_w = ui.available_width().max(40.0);
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(bar_w, bar_h), egui::Sense::hover());

                    let track_color = if app.dark_theme
                    {
                        egui::Color32::from_rgb(45, 55, 72)
                    }
                    else
                    {
                        egui::Color32::from_rgb(226, 232, 240)
                    };

                    ui.painter().rect_filled(rect, Rounding::ZERO, track_color);

                    let fill_rect =
                        egui::Rect::from_min_size(rect.min, egui::vec2(bar_w * frac, bar_h));
                    ui.painter().rect_filled(fill_rect, Rounding::ZERO, algo_color(algo));

                    ui.painter().text(
                        egui::pos2(rect.left() + 6.0, rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        format!("{:.2}s", dur.as_secs_f32()),
                        egui::FontId::proportional(11.5),
                        egui::Color32::from_rgb(15, 23, 42),
                    );
                });
            }
        });

        // Card 3: Session Info
        card_frame(ui, palette, card_w, height, "Session Info", |ui|
        {
            ui.label(RichText::new(format!("Mode: Mock Stream")).color(palette.text));
            ui.label(RichText::new(format!("Functions Cached: {}", app.results.len())).color(palette.muted));
            ui.label(RichText::new("Mouse Wheel: Zoom around cursor").color(palette.muted));
            ui.label(RichText::new("Drag: Pan  |  Ctrl+Wheel: Zoom").color(palette.muted));
        });
    });
}

fn card_frame(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    width: f32,
    height: f32,
    title: &str,
    content: impl FnOnce(&mut egui::Ui),
)
{
    let frame = egui::Frame::none()
        .fill(palette.card_bg)
        .stroke(Stroke::new(1.0, palette.card_border))
        .rounding(Rounding::ZERO)
        .inner_margin(egui::Margin::same(14.0));

    let inner_w = (width - 28.0).max(120.0);
    let inner_h = (height - 28.0).max(100.0);

    ui.allocate_ui_with_layout(
        egui::vec2(width, height),
        egui::Layout::top_down(egui::Align::Min),
        |ui|
        {
            frame.show(ui, |ui|
            {
                ui.set_min_size(egui::vec2(inner_w, inner_h));
                ui.set_max_width(inner_w);
                ui.label(RichText::new(title).size(14.0).strong().color(palette.text));
                ui.add_space(6.0);
                content(ui);
            });
        },
    );
}