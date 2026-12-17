use std::time::Duration;

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AlgorithmKind
{
    PSO,
    PSO_X,
    SGO,
    DE,
    SHADE,
    MPEDE,
}

impl AlgorithmKind
{
    pub const ALL: [Self; 6] =
    [
        Self::PSO,
        Self::PSO_X,
        Self::SGO,
        Self::DE,
        Self::SHADE,
        Self::MPEDE,
    ];

    pub fn label(self) -> &'static str
    {
        match self
        {
            Self::PSO   => "PSO",
            Self::PSO_X => "PSO_X",
            Self::SGO   => "SGO",
            Self::DE    => "DE",
            Self::SHADE => "SHADE",
            Self::MPEDE => "MPEDE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SuiteKind
{
    CEC2014,
    CEC2017,
    CEC2019,
    CEC2020,
    CEC2021,
}

impl SuiteKind
{
    pub const ALL: [Self; 5] =
    [
        Self::CEC2014,
        Self::CEC2017,
        Self::CEC2019,
        Self::CEC2020,
        Self::CEC2021,
    ];

    pub fn label(self) -> &'static str
    {
        match self
        {
            Self::CEC2014 => "CEC 2014",
            Self::CEC2017 => "CEC 2017",
            Self::CEC2019 => "CEC 2019",
            Self::CEC2020 => "CEC 2020",
            Self::CEC2021 => "CEC 2021",
        }
    }

    pub fn max_functions(self) -> usize
    {
        match self
        {
            Self::CEC2014 | Self::CEC2017 => 30,
            Self::CEC2019 | Self::CEC2020 | Self::CEC2021 => 10,
        }
    }

    pub fn has_fixed_dimensions(self) -> bool
    {
        matches!(self, Self::CEC2019)
    }

    pub fn available_dimensions(self) -> &'static [usize]
    {
        match self
        {
            Self::CEC2014 | Self::CEC2017 => &[10, 20, 30, 50, 100],
            Self::CEC2019                 => &[10],
            Self::CEC2020                 => &[5, 10, 15, 20, 30, 50, 100],
            Self::CEC2021                 => &[10, 20],
        }
    }

    pub fn default_dimension(self) -> usize
    {
        10
    }

    /// Returns the fixed dimension for suites like CEC 2019 where each function has its own D.
    pub fn fixed_dimension_for(self, func_num: usize) -> Option<usize>
    {
        match self
        {
            Self::CEC2019 => Some(match func_num
            {
                1 => 9,
                2 => 16,
                3 => 18,
                _ => 10,
            }),
            _ => None,
        }
    }

    pub fn optimal_value(self, func_num: usize) -> f64
    {
        match self
        {
            Self::CEC2014 | Self::CEC2017 => (func_num as f64) * 100.0,
            Self::CEC2019 => 1.0,
            Self::CEC2020 | Self::CEC2021 => match func_num
            {
                1  => 100.0,
                2  => 1100.0,
                3  => 700.0,
                4  => 1900.0,
                5  => 1700.0,
                6  => 1600.0,
                7  => 2100.0,
                8  => 2200.0,
                9  => 2400.0,
                10 => 2500.0,
                _  => 0.0,
            },
        }
    }

    pub fn function_label(self, func_num: usize) -> String
    {
        format!("{} - F{}", self.label(), func_num)
    }
}

#[derive(Debug, Clone)]
pub struct RunConfig
{
    pub suite: SuiteKind,
    pub functions: Vec<usize>,
    pub algorithms: Vec<AlgorithmKind>,
    pub dim: usize,
    pub pop_size: usize,
    pub max_iter: usize,
}

#[derive(Debug, Clone)]
pub enum RunMessage
{
    Started
    {
        func_num: usize,
        func_name: String,
        optimum: f64,
        dim: usize,
    },
    Progress
    {
        func_num: usize,
        algo: AlgorithmKind,
        evals: usize,
        best_score: f64,
    },
    AlgoFinished
    {
        func_num: usize,
        algo: AlgorithmKind,
        best_score: f64,
        elapsed: Duration,
    },
    AllFinished,
    Cancelled,
}