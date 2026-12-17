// Convergence graph, optimal line, ←/→ arrows, zoom reset, log toggle
use crate::gui::app::MetaHeuristicsApp;
use crate::gui::components::{algo_color, ThemePalette};
use eframe::egui::{self, RichText, Rounding, Stroke};
use egui_plot::{Corner, HLine, Legend, Line, LineStyle, Plot, PlotBounds, PlotPoints};

pub fn show(ui: &mut egui::Ui, app: &mut MetaHeuristicsApp, palette: &ThemePalette, height: f32)
{
    let frame = egui::Frame::none()
        .fill(palette.card_bg)
        .stroke(Stroke::new(1.0, palette.card_border))
        .rounding(Rounding::ZERO)
        .inner_margin(egui::Margin::same(16.0));

    let inner_w = (ui.available_width() - 32.0).max(200.0);
    let inner_h = (height - 32.0).max(200.0);

    frame.show(ui, |ui|
    {
        ui.set_min_size(egui::vec2(inner_w, inner_h));
        ui.set_max_width(inner_w);

        let keys: Vec<usize> = app.results.keys().copied().collect();
        let count = keys.len();
        let current_idx = if count > 0 { app.displayed_func_idx.min(count - 1) } else { 0 };

        // Header toolbar: title + arrow navigation + zoom/scale/clear controls
        ui.horizontal(|ui|
        {
            ui.label(RichText::new("Convergence Curve").size(16.0).strong().color(palette.text));

            if count > 0
            {
                ui.add_space(10.0);

                if ui.add_enabled(count > 1, egui::Button::new("◀")).clicked()
                {
                    app.displayed_func_idx = if current_idx == 0 { count - 1 } else { current_idx - 1 };
                    app.reset_zoom_requested = true;
                }

                let active_key = keys[current_idx];
                egui::ComboBox::from_id_source("func_nav_combo")
                    .selected_text(format!("F{}  ({}/{})", active_key, current_idx + 1, count))
                    .width(120.0)
                    .show_ui(ui, |ui|
                    {
                        for (i, &k) in keys.iter().enumerate()
                        {
                            if ui.selectable_label(i == current_idx, format!("F{}", k)).clicked()
                            {
                                app.displayed_func_idx = i;
                                app.reset_zoom_requested = true;
                            }
                        }
                    });

                if ui.add_enabled(count > 1, egui::Button::new("▶")).clicked()
                {
                    app.displayed_func_idx = (current_idx + 1) % count;
                    app.reset_zoom_requested = true;
                }
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui|
            {
                if ui.button("Clear All").clicked()
                {
                    app.clear_all();
                }
                if ui.button("Reset Zoom").clicked()
                {
                    app.reset_zoom_requested = true;
                }
                let scale_label = if app.use_log_scale { "Log10 Error" } else { "Linear" };
                if ui.button(scale_label).clicked()
                {
                    app.use_log_scale = !app.use_log_scale;
                    app.reset_zoom_requested = true;
                }
            });
        });

        ui.add_space(8.0);

        let plot_h = (inner_h - 46.0).max(160.0);
        let Some(active_key) = app.current_func_key() else
        {
            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, plot_h),
                egui::Layout::centered_and_justified(egui::Direction::TopDown),
                |ui|
                {
                    ui.label(
                        RichText::new("Select a suite, functions, and algorithms, then click Run Benchmark.")
                            .color(palette.muted),
                    );
                },
            );
            return;
        };

        let use_log   = app.use_log_scale;
        let reset_now = std::mem::take(&mut app.reset_zoom_requested);
        let (scroll_y, ctrl_held) = ui.ctx().input(|i| (i.smooth_scroll_delta.y, i.modifiers.ctrl));

        let Some(func_res) = app.results.get(&active_key) else { return; };

        let (y_label, opt_y, opt_name) = if use_log
        {
            ("log10(f(x) - f*)", -12.0, "Optimal Floor (1e-12)")
        }
        else
        {
            ("Fitness f(x)", func_res.optimum, "Optimal Value (f*)")
        };

        let label_col_w = 20.0;
        let label_gap   = 6.0;
        let plot_w      = (inner_w - label_col_w - label_gap).max(160.0);

        let mut plot = Plot::new("convergence_plot")
            .width(plot_w)
            .height(plot_h)
            .allow_scroll(false)
            .allow_zoom(true)
            .allow_drag(true)
            .x_axis_label("Function Evaluations (FEs)")
            .legend(Legend::default().position(Corner::RightTop));

        if reset_now
        {
            plot = plot.reset();
        }

        ui.horizontal_top(|ui|
        {
            ui.spacing_mut().item_spacing.x = label_gap;

            // Dedicated vertical strip for the Y-axis title (prevents overlap with tick numbers)
            let (label_rect, _) =
                ui.allocate_exact_size(egui::vec2(label_col_w, plot_h), egui::Sense::hover());

            let galley = ui.painter().layout_no_wrap(
                y_label.to_string(),
                egui::FontId::proportional(12.5),
                palette.muted,
            );
            let pos = egui::pos2(
                label_rect.center().x - galley.size().y * 0.5,
                label_rect.center().y + galley.size().x * 0.5,
            );
            let mut text_shape = egui::epaint::TextShape::new(pos, galley, palette.muted);
            text_shape.angle = -std::f32::consts::FRAC_PI_2;
            ui.painter().add(text_shape);

            plot.show(ui, |plot_ui|
            {
                // Bare mouse-wheel zoom centered on cursor
                if plot_ui.response().hovered() && !ctrl_held && scroll_y.abs() > 0.0
                {
                    let bounds = plot_ui.plot_bounds();
                    let min    = bounds.min();
                    let max    = bounds.max();
                    let center = plot_ui.pointer_coordinate().unwrap_or_else(|| bounds.center());
                    let scale  = (-scroll_y as f64 * 0.003).exp().clamp(0.65, 1.5);

                    let new_min_x = center.x - (center.x - min[0]) * scale;
                    let new_max_x = center.x + (max[0] - center.x) * scale;
                    let new_min_y = center.y - (center.y - min[1]) * scale;
                    let new_max_y = center.y + (max[1] - center.y) * scale;

                    if (new_max_x - new_min_x).is_finite() && (new_max_y - new_min_y).is_finite()
                    {
                        plot_ui.set_plot_bounds(PlotBounds::from_min_max(
                            [new_min_x, new_min_y],
                            [new_max_x, new_max_y],
                        ));
                    }
                }

                // Solid horizontal reference line indicating optimal value / minimum error floor
                plot_ui.hline(
                    HLine::new(opt_y)
                        .name(opt_name)
                        .color(palette.opt_line)
                        .width(2.0)
                        .style(LineStyle::Solid),
                );

                for (&algo, curve) in &func_res.curves
                {
                    let points: PlotPoints = curve
                        .iter()
                        .map(|&[evals, val]|
                        {
                            let y = if use_log
                            {
                                (val - func_res.optimum).max(1e-12).log10()
                            }
                            else
                            {
                                val
                            };
                            [evals, y]
                        })
                        .collect();

                    plot_ui.line(
                        Line::new(points)
                            .name(algo.label())
                            .color(algo_color(algo))
                            .width(2.2),
                    );
                }
            });
        });
    });
}