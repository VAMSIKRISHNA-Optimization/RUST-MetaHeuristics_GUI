#![allow(non_snake_case, non_camel_case_types)]

use crate::core::problem::Problem;
use std::os::raw::c_int;
use std::sync::Mutex;

static CEC14_FFI_LOCK: Mutex<()> = Mutex::new(());

#[link(name = "cec14", kind = "static")]
unsafe extern "C"
{
    pub unsafe fn cec14_test_func
    (
        x: *const f64,
        f: *mut f64,
        nx: c_int,
        mx: c_int,
        func_num: c_int,
    );
}

pub struct Cec2014
{
    func_num : usize, // 1 to 30
    dim      : usize, // 2, 10, 20, 30, 50, or 100
    lb       : Vec<f64>,
    ub       : Vec<f64>,
}

impl Cec2014
{
    pub fn new(func_num: usize, dim: usize) -> Self
    {
        assert!
        (
            (1..=30).contains(&func_num),
            "CEC2014 only has functions F1 to F30 (got {}).",
            func_num
        );
        assert!
        (
            matches!(dim, 2 | 10 | 20 | 30 | 50 | 100),
            "CEC2014 only supports dimensions 2, 10, 20, 30, 50, or 100 (got {}).",
            dim
        );
        if dim == 2
        {
            assert!
            (
                !((17..=22).contains(&func_num) || (29..=30).contains(&func_num)),
                "CEC2014 Hybrid and Hybrid-Composition functions (F17-F22, F29-F30) are not defined for dim = 2."
            );
        }

        Self
        {
            func_num,
            dim,
            lb: vec![-100.0; dim],
            ub: vec![100.0; dim],
        }
    }
}

impl Problem for Cec2014
{
    fn dimensions(&self) -> usize
    {
        self.dim
    }

    fn function_number(&self) -> usize
    {
        self.func_num
    }

    fn bounds(&self) -> (&[f64], &[f64])
    {
        (&self.lb, &self.ub)
    }

    fn name(&self) -> &str
    {
        match self.func_num
        {
            1  => "F1: Rotated High Conditioned Elliptic Function",
            2  => "F2: Rotated Bent Cigar Function",
            3  => "F3: Rotated Discus Function",
            4  => "F4: Shifted and Rotated Rosenbrock's Function",
            5  => "F5: Shifted and Rotated Ackley's Function",
            6  => "F6: Shifted and Rotated Weierstrass Function",
            7  => "F7: Shifted and Rotated Griewank's Function",
            8  => "F8: Shifted Rastrigin's Function",
            9  => "F9: Shifted and Rotated Rastrigin's Function",
            10 => "F10: Shifted Schwefel's Function",
            11 => "F11: Shifted and Rotated Schwefel's Function",
            12 => "F12: Shifted and Rotated Katsuura Function",
            13 => "F13: Shifted and Rotated HappyCat Function",
            14 => "F14: Shifted and Rotated HGBat Function",
            15 => "F15: Shifted and Rotated Expanded Griewank's plus Rosenbrock's Function",
            16 => "F16: Shifted and Rotated Expanded Scaffer's F6 Function",
            17 => "F17: Hybrid Function 1 (N=3)",
            18 => "F18: Hybrid Function 2 (N=3)",
            19 => "F19: Hybrid Function 3 (N=4)",
            20 => "F20: Hybrid Function 4 (N=4)",
            21 => "F21: Hybrid Function 5 (N=5)",
            22 => "F22: Hybrid Function 6 (N=5)",
            23 => "F23: Composition Function 1 (N=5)",
            24 => "F24: Composition Function 2 (N=3)",
            25 => "F25: Composition Function 3 (N=3)",
            26 => "F26: Composition Function 4 (N=5)",
            27 => "F27: Composition Function 5 (N=5)",
            28 => "F28: Composition Function 6 (N=5)",
            29 => "F29: Composition Function 7 (N=3)",
            30 => "F30: Composition Function 8 (N=3)",
            _  => panic!("Invalid function number for CEC2014: {}", self.func_num),
        }
    }

    fn suite_name(&self) -> &str
    {
        "CEC 2014 Benchmark Suite"
    }

    fn optimal_value(&self) -> f64
    {
        (self.func_num as f64) * 100.0
    }

    fn evaluate(&self, solution: &[f64]) -> f64
    {
        assert_eq!(solution.len(), self.dim, "Input vector dimension mismatch!");

        let mut fitness: f64 = 0.0;
        let _guard = CEC14_FFI_LOCK.lock().expect("CEC2014 FFI mutex poisoned");

        unsafe
        {
            cec14_test_func
            (
                solution.as_ptr(),
                &mut fitness as *mut f64,
                self.dim as c_int,
                1,
                self.func_num as c_int,
            );
        }

        fitness
    }

    fn evaluate_batch(&self, population: &ndarray::Array2<f64>, fitnesses: &mut ndarray::Array1<f64>)
    {
        let (num_samples, num_dims) = population.dim();
        assert_eq!(num_dims, self.dim, "Dimension mismatch in batch evaluation!");
        assert_eq!(fitnesses.len(), num_samples, "Fitness score array size mismatch!");

        let pop_slice = population
            .as_slice()
            .expect("Population Array2 must be contiguous in standard (row-major) layout");
        let fit_slice = fitnesses
            .as_slice_mut()
            .expect("Fitness Array1 must be contiguous in memory");

        let _guard = CEC14_FFI_LOCK.lock().expect("CEC2014 FFI mutex poisoned");

        unsafe
        {
            cec14_test_func
            (
                pop_slice.as_ptr(),
                fit_slice.as_mut_ptr(),
                self.dim as c_int,
                num_samples as c_int,
                self.func_num as c_int,
            );
        }
    }
}