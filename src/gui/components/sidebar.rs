// Navigation + algorithm/suite/function checkboxes + Run/Stop/Clear
use crate::execution::types::{AlgorithmKind, SuiteKind};
use crate::gui::app::MetaHeuristicsApp;
use crate::gui::components::{algo_color, ThemePalette};
use eframe::egui::{self, RichText, Rounding, Stroke};

pub fn show(ctx: &egui::Context, app: &mut MetaHeuristicsApp, palette: &ThemePalette)
{
    let panel_frame = egui::Frame::none()
        .fill(palette.sidebar_bg)
        .stroke(Stroke::new(1.0, palette.card_border))
        .inner_margin(egui::Margin::same(16.0));

    egui::SidePanel::left("sidebar")
        .resizable(false)
        .exact_width(250.0)
        .frame(panel_frame)
        .show(ctx, |ui|
        {
            ui.label(RichText::new("MetaHeuristics").size(19.0).strong().color(palette.text));
            ui.label(RichText::new("Benchmark Workbench").size(12.0).color(palette.muted));
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(10.0);

            egui::ScrollArea::vertical().show(ui, |ui|
            {
                // Benchmark suite dropdown
                ui.label(RichText::new("Benchmark Suite").strong().color(palette.text));
                ui.add_space(4.0);

                let prev_suite = app.selected_suite;
                egui::ComboBox::from_id_source("suite_selector")
                    .selected_text(app.selected_suite.label())
                    .width(ui.available_width())
                    .show_ui(ui, |ui|
                    {
                        for suite in SuiteKind::ALL
                        {
                            ui.selectable_value(&mut app.selected_suite, suite, suite.label());
                        }
                    });

                if app.selected_suite != prev_suite
                {
                    let max_fn = app.selected_suite.max_functions();
                    app.selected_funcs.retain(|&f| f >= 1 && f <= max_fn);
                    if app.selected_funcs.is_empty()
                    {
                        for f in 1..=max_fn.min(3)
                        {
                            app.selected_funcs.insert(f);
                        }
                    }

                    let valid_dims = app.selected_suite.available_dimensions();
                    if !valid_dims.contains(&app.selected_dim)
                    {
                        app.selected_dim = app.selected_suite.default_dimension();
                    }
                }

                ui.add_space(12.0);

                // Dimension selector (read-only notice for CEC 2019's fixed per-function dims)
                ui.label(RichText::new("Dimension").strong().color(palette.text));
                ui.add_space(4.0);

                if app.selected_suite.has_fixed_dimensions()
                {
                    let fixed_frame = egui::Frame::none()
                        .fill(palette.card_bg)
                        .stroke(Stroke::new(1.0, palette.card_border))
                        .rounding(Rounding::ZERO)
                        .inner_margin(egui::Margin::symmetric(8.0, 5.0));

                    fixed_frame.show(ui, |ui|
                    {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("Fixed (F1:9D, F2:16D, F3:18D, F4-10:10D)")
                                .size(11.5)
                                .color(palette.muted),
                        );
                    });
                }
                else
                {
                    let valid_dims = app.selected_suite.available_dimensions();
                    egui::ComboBox::from_id_source("dimension_selector")
                        .selected_text(format!("{}D", app.selected_dim))
                        .width(ui.available_width())
                        .show_ui(ui, |ui|
                        {
                            for &d in valid_dims
                            {
                                ui.selectable_value(&mut app.selected_dim, d, format!("{}D", d));
                            }
                        });
                }

                // Function selection toggles
                let max_fn = app.selected_suite.max_functions();
                ui.horizontal(|ui|
                {
                    ui.label(RichText::new("Functions").strong().color(palette.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui|
                    {
                        if ui.small_button("None").clicked()
                        {
                            app.selected_funcs.clear();
                        }
                        if ui.small_button("All").clicked()
                        {
                            for f in 1..=max_fn
                            {
                                app.selected_funcs.insert(f);
                            }
                        }
                    });
                });
                ui.add_space(4.0);

                ui.horizontal_wrapped(|ui|
                {
                    for f in 1..=max_fn
                    {
                        let selected = app.selected_funcs.contains(&f);
                        if ui.selectable_label(selected, format!("F{}", f)).clicked()
                        {
                            if selected
                            {
                                app.selected_funcs.remove(&f);
                            }
                            else
                            {
                                app.selected_funcs.insert(f);
                            }
                        }
                    }
                });

                ui.add_space(14.0);

                // Algorithm checkboxes with color dots
                ui.label(RichText::new("Algorithms").strong().color(palette.text));
                ui.add_space(4.0);

                for algo in AlgorithmKind::ALL
                {
                    let mut checked = app.selected_algos.contains(&algo);
                    ui.horizontal(|ui|
                    {
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                        ui.painter().circle_filled(rect.center(), 4.5, algo_color(algo));
                        if ui.checkbox(&mut checked, algo.label()).changed()
                        {
                            if checked
                            {
                                app.selected_algos.insert(algo);
                            }
                            else
                            {
                                app.selected_algos.remove(&algo);
                            }
                        }
                    });
                }

                ui.add_space(14.0);

                // Parameters
                ui.label(RichText::new("Parameters").strong().color(palette.text));
                ui.add_space(4.0);
                egui::Grid::new("param_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui|
                {
                    ui.label(RichText::new("Pop Size").color(palette.muted));
                    ui.add(egui::DragValue::new(&mut app.pop_size).range(10..=500));
                    ui.end_row();

                    ui.label(RichText::new("Max Iter").color(palette.muted));
                    ui.add(egui::DragValue::new(&mut app.max_iter).range(50..=10_000));
                    ui.end_row();
                });

                ui.add_space(18.0);

                // Run / Stop / Clear All buttons
                let can_run = !app.is_running
                    && !app.selected_algos.is_empty()
                    && !app.selected_funcs.is_empty();

                let run_btn = egui::Button::new(RichText::new("Run Benchmark").strong())
                    .rounding(Rounding::same(8.0))
                    .min_size(egui::vec2(ui.available_width(), 34.0));
                if ui.add_enabled(can_run, run_btn).clicked()
                {
                    app.start_run();
                }

                ui.add_space(6.0);

                ui.horizontal(|ui|
                {
                    let half = (ui.available_width() - 8.0) * 0.5;
                    let stop_btn = egui::Button::new("Stop")
                        .rounding(Rounding::same(8.0))
                        .min_size(egui::vec2(half, 30.0));
                    if ui.add_enabled(app.is_running, stop_btn).clicked()
                    {
                        app.stop_run();
                    }

                    let clear_btn = egui::Button::new("Clear All")
                        .rounding(Rounding::same(8.0))
                        .min_size(egui::vec2(half, 30.0));
                    if ui.add(clear_btn).clicked()
                    {
                        app.clear_all();
                    }
                });
            });
        });
}