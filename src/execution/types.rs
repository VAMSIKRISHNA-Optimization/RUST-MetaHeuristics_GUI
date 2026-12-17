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