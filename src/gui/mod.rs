pub mod app;
pub mod components;

use eframe::egui;

pub fn run_gui() -> eframe::Result<()>
{
    let options = eframe::NativeOptions
    {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title("MetaHeuristics Studio"),
        ..Default::default()
    };

    eframe::run_native(
        "MetaHeuristics Studio",
        options,
        Box::new(|cc| Ok(Box::new(app::MetaHeuristicsApp::new(cc)))),
    )
}