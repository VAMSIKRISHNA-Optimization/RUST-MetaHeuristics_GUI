pub mod conv_chart;
pub mod sidebar;
pub mod summary;

use crate::execution::types::AlgorithmKind;

use eframe::egui::Color32;

pub fn algo_color(algo: AlgorithmKind) -> Color32
{
    match algo
    {
        AlgorithmKind::PSO   => Color32::from_rgb(77, 171, 247),
        AlgorithmKind::PSO_X => Color32::from_rgb(56, 217, 169),
        AlgorithmKind::SGO   => Color32::from_rgb(255, 169, 77),
        AlgorithmKind::DE    => Color32::from_rgb(255, 107, 107),
        AlgorithmKind::SHADE => Color32::from_rgb(177, 151, 252),
        AlgorithmKind::MPEDE => Color32::from_rgb(240, 101, 149),
    }
}

pub struct ThemePalette
{
    pub bg: Color32,
    pub sidebar_bg: Color32,
    pub card_bg: Color32,
    pub card_border: Color32,
    pub contrast_bg: Color32,
    pub contrast_text: Color32,
    pub contrast_muted: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub opt_line: Color32,
}

impl ThemePalette
{
    pub fn from_dark(dark: bool) -> Self
    {
        if dark
        {
            Self
            {
                bg: Color32::from_rgb(22, 29, 39),
                sidebar_bg: Color32::from_rgb(31, 41, 55),
                card_bg: Color32::from_rgb(32, 41, 54),
                card_border: Color32::from_rgb(52, 65, 84),
                contrast_bg: Color32::from_rgb(248, 250, 252),
                contrast_text: Color32::from_rgb(17, 24, 39),
                contrast_muted: Color32::from_rgb(100, 116, 139),
                text: Color32::from_rgb(235, 240, 246),
                muted: Color32::from_rgb(148, 163, 184),
                opt_line: Color32::from_rgb(255, 212, 59),
            }
        }
        else
        {
            Self
            {
                bg: Color32::from_rgb(241, 245, 249),
                sidebar_bg: Color32::from_rgb(255, 255, 255),
                card_bg: Color32::from_rgb(255, 255, 255),
                card_border: Color32::from_rgb(226, 232, 240),
                contrast_bg: Color32::from_rgb(30, 41, 59),
                contrast_text: Color32::from_rgb(248, 250, 252),
                contrast_muted: Color32::from_rgb(148, 163, 184),
                text: Color32::from_rgb(15, 23, 42),
                muted: Color32::from_rgb(100, 116, 139),
                opt_line: Color32::from_rgb(220, 38, 38),
            }
        }
    }
}