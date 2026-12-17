use crate::execution::runner;
use crate::execution::types::{AlgorithmKind, RunConfig, RunMessage, SuiteKind};
use crate::gui::components::{conv_chart, sidebar, summary, ThemePalette};
use eframe::egui::{self, RichText, Stroke};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

pub struct FunctionResult
{
    pub func_num    : usize,
    pub name        : String,
    pub optimum     : f64,
    pub dim         : usize,
    pub curves      : BTreeMap<AlgorithmKind, Vec<[f64; 2]>>,
    pub best_scores : BTreeMap<AlgorithmKind, f64>,
    pub timings     : BTreeMap<AlgorithmKind, Duration>,
}

pub struct MetaHeuristicsApp
{
    pub selected_suite  : SuiteKind,
    pub selected_algos  : BTreeSet<AlgorithmKind>,
    pub selected_funcs  : BTreeSet<usize>,

    pub selected_dim    : usize,
    pub pop_size        : usize,
    pub max_iter        : usize,

    pub displayed_func_idx  : usize,
    pub use_log_scale       : bool,
    pub dark_theme          : bool,
    pub reset_zoom_requested: bool,

    pub is_running  : bool,
    pub status_text : String,
    pub cancel_flag : Option<Arc<AtomicBool>>,
    pub rx          : Option<Receiver<RunMessage>>,
    pub results     : BTreeMap<usize, FunctionResult>,
}

impl MetaHeuristicsApp
{
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self
    {
        let selected_algos: BTreeSet<AlgorithmKind> = AlgorithmKind::ALL.into_iter().collect();
        let selected_funcs: BTreeSet<usize>         = (1..=3).collect();

        Self
        {
            selected_suite  : SuiteKind::CEC2019,
            selected_algos  ,
            selected_funcs  ,
            selected_dim    : crate::DEFAULT_DIMENSIONS,
            pop_size        : crate::DEFAULT_POPULATION_SIZE,
            max_iter        : crate::DEFAULT_ITERATIONS,
            displayed_func_idx  : 0,
            use_log_scale       : true,
            dark_theme          : true,
            reset_zoom_requested: false,
            is_running  : false,
            status_text : "Ready".to_string(),
            cancel_flag : None,
            rx          : None,
            results     : BTreeMap::new(),
        }
    }

    pub fn current_func_key(&self) -> Option<usize>
    {
        if self.results.is_empty()
        {
            return None;
        }
        let idx = self.displayed_func_idx.min(self.results.len() - 1);
        self.results.keys().nth(idx).copied()
    }

    pub fn start_run(&mut self)
    {
        self.stop_run();
        self.results.clear();
        self.displayed_func_idx = 0;
        self.reset_zoom_requested = true;

        let config = RunConfig
        {
            suite: self.selected_suite,
            functions: self.selected_funcs.iter().copied().collect(),
            algorithms: self.selected_algos.iter().copied().collect(),
            pop_size: self.pop_size,
            max_iter: self.max_iter,
            dim: self.selected_dim,
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let rx     = runner::spawn_mock_run(config, Arc::clone(&cancel));

        self.cancel_flag = Some(cancel);
        self.rx          = Some(rx);
        self.is_running  = true;
        self.status_text = "Starting...".to_string();
    }

    pub fn stop_run(&mut self)
    {
        if let Some(flag) = &self.cancel_flag
        {
            flag.store(true, Ordering::Relaxed);
        }
    }

    pub fn clear_all(&mut self)
    {
        self.stop_run();
        self.rx = None;
        self.cancel_flag = None;
        self.is_running = false;
        self.results.clear();
        self.displayed_func_idx = 0;
        self.reset_zoom_requested = true;
        self.status_text = "Cleared — ready".to_string();
    }

    fn poll_messages(&mut self)
    {
        let mut drained = Vec::new();
        let mut disconnected = false;

        if let Some(rx) = &self.rx
        {
            loop
            {
                match rx.try_recv()
                {
                    Ok(msg) => drained.push(msg),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) =>
                    {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        for msg in drained
        {
            match msg
            {
                RunMessage::Started { func_num, func_name, optimum, dim } =>
                {
                    self.results.entry(func_num).or_insert_with(|| FunctionResult
                    {
                        func_num,
                        name: func_name,
                        optimum,
                        dim,
                        curves: BTreeMap::new(),
                        best_scores: BTreeMap::new(),
                        timings: BTreeMap::new(),
                    });
                    if self.results.len() == 1
                    {
                        self.displayed_func_idx = 0;
                        self.reset_zoom_requested = true;
                    }
                    self.status_text = format!("Running F{} ({}D)...", func_num, dim);
                }
                RunMessage::Progress { func_num, algo, evals, best_score } =>
                {
                    if let Some(entry) = self.results.get_mut(&func_num)
                    {
                        entry.curves.entry(algo).or_default().push([evals as f64, best_score]);
                        entry.best_scores.insert(algo, best_score);
                    }
                }
                RunMessage::AlgoFinished { func_num, algo, best_score, elapsed } =>
                {
                    if let Some(entry) = self.results.get_mut(&func_num)
                    {
                        entry.best_scores.insert(algo, best_score);
                        entry.timings.insert(algo, elapsed);
                    }
                }
                RunMessage::AllFinished =>
                {
                    self.is_running = false;
                    self.rx = None;
                    self.cancel_flag = None;
                    self.status_text = "Completed".to_string();
                }
                RunMessage::Cancelled =>
                {
                    self.is_running = false;
                    self.rx = None;
                    self.cancel_flag = None;
                    self.status_text = "Cancelled".to_string();
                }
            }
        }

        if disconnected && self.is_running
        {
            self.is_running = false;
            self.rx = None;
            self.cancel_flag = None;
        }
    }
}

impl eframe::App for MetaHeuristicsApp
{
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame)
    {
        self.poll_messages();
        if self.is_running
        {
            ctx.request_repaint_after(Duration::from_millis(33));
        }

        let mut visuals = if self.dark_theme
        {
            egui::Visuals::dark()
        }
        else
        {
            egui::Visuals::light()
        };

        visuals.window_rounding                 = egui::Rounding::ZERO;
        visuals.menu_rounding                   = egui::Rounding::ZERO;
        visuals.widgets.noninteractive.rounding = egui::Rounding::ZERO;
        visuals.widgets.inactive.rounding       = egui::Rounding::ZERO;
        visuals.widgets.hovered.rounding        = egui::Rounding::ZERO;
        visuals.widgets.active.rounding         = egui::Rounding::ZERO;
        visuals.widgets.open.rounding           = egui::Rounding::ZERO;
        ctx.set_visuals(visuals);

        let palette = ThemePalette::from_dark(self.dark_theme);

        // Top header bar
        let top_frame = egui::Frame::none()
            .fill(palette.bg)
            .stroke(Stroke::new(1.0, palette.card_border))
            .inner_margin(egui::Margin::symmetric(18.0, 10.0));

        egui::TopBottomPanel::top("top_bar")
            .exact_height(52.0)
            .frame(top_frame)
            .show(ctx, |ui|
            {
                ui.horizontal(|ui|
                {
                    ui.label(RichText::new("Dashboard").size(18.0).strong().color(palette.text));
                    ui.add_space(12.0);
                    ui.label(RichText::new(&self.status_text).size(13.0).color(palette.muted));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui|
                    {
                        let theme_btn = if self.dark_theme { "Light Mode" } else { "Dark Mode" };
                        if ui.button(theme_btn).clicked()
                        {
                            self.dark_theme = !self.dark_theme;
                        }
                    });
                });
            });

        // Left sidebar
        sidebar::show(ctx, self, &palette);

        // Main dashboard area
        let main_frame = egui::Frame::none()
            .fill(palette.bg)
            .inner_margin(egui::Margin::same(16.0));

        egui::CentralPanel::default().frame(main_frame).show(ctx, |ui|
        {
            let avail    = ui.available_size();
            let gap      = 14.0;
            let top_h    = (avail.y * 0.62).max(300.0);
            let bottom_h = (avail.y - top_h - gap).max(145.0);

            ui.spacing_mut().item_spacing.x = gap;
            ui.horizontal(|ui|
            {
                let summary_w = 270.0_f32.min(avail.x * 0.30);
                let chart_w   = (avail.x - summary_w - gap).max(300.0);

                ui.allocate_ui_with_layout(
                    egui::vec2(summary_w, top_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| summary::show_top_card(ui, self, &palette, top_h),
                );

                ui.allocate_ui_with_layout(
                    egui::vec2(chart_w, top_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| conv_chart::show(ui, self, &palette, top_h),
                );
            });

            ui.add_space(gap);
            summary::show_bottom_row(ui, self, &palette, bottom_h);
        });
    }
}