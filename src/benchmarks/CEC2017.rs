#![allow(non_snake_case, non_camel_case_types)]

use crate::core::problem::Problem;
use std::os::raw::c_int;
use std::sync::Mutex;

static CEC17_FFI_LOCK: Mutex<()> = Mutex::new(());

#[link(name = "cec17", kind = "static")]
unsafe extern "C" 
{
    pub unsafe fn cec17_test_func
    (
        x: *const f64,
        f: *mut f64,
        nx: c_int,
        mx: c_int,
        func_num: c_int,
    );
}

pub struct Cec2017 
{
    func_num : usize, // 1 to 30 (Note: F2 is officially deprecated in competition scoring)
    dim      : usize, // 2, 10, 30, 50, or 100
    lb       : Vec<f64>,
    ub       : Vec<f64>,
}

impl Cec2017 
{
    pub fn new(func_num: usize, dim: usize) -> Self 
    {
        assert!
        (
            (1..=30).contains(&func_num) && func_num != 2,
            "CEC2017 valid functions are F1 and F3..=F30 (F2 was officially deleted from the suite)."
        );
        assert!
        (
            matches!(dim, 2 | 10 | 30 | 50 | 100),
            "CEC2017 only supports dimensions 2, 10, 30, 50, or 100 (got {}).",
            dim
        );
        if func_num > 10 
        {
            assert!
            (
                dim >= 10,
                "CEC2017 Hybrid and Composition functions (F11-F30) require dim >= 10 (got {}).",
                dim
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

impl Problem for Cec2017 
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
            1  => "F1: Shifted and Rotated Bent Cigar Function",
            2  => "F2: Shifted and Rotated Sum of Different Power Function (Deprecated)",
            3  => "F3: Shifted and Rotated Zakharov Function",
            4  => "F4: Shifted and Rotated Rosenbrock's Function",
            5  => "F5: Shifted and Rotated Rastrigin's Function",
            6  => "F6: Shifted and Rotated Expanded Scaffer's F6 Function",
            7  => "F7: Shifted and Rotated Lunacek Bi-Rastrigin Function",
            8  => "F8: Shifted and Rotated Non-Continuous Rastrigin's Function",
            9  => "F9: Shifted and Rotated Levy Function",
            10 => "F10: Shifted and Rotated Schwefel's Function",
            11 => "F11: Hybrid Function 1 (N=3)",
            12 => "F12: Hybrid Function 2 (N=3)",
            13 => "F13: Hybrid Function 3 (N=3)",
            14 => "F14: Hybrid Function 4 (N=4)",
            15 => "F15: Hybrid Function 5 (N=4)",
            16 => "F16: Hybrid Function 6 (N=4)",
            17 => "F17: Hybrid Function 7 (N=5)",
            18 => "F18: Hybrid Function 8 (N=5)",
            19 => "F19: Hybrid Function 9 (N=5)",
            20 => "F20: Hybrid Function 10 (N=6)",
            21 => "F21: Composition Function 1 (N=3)",
            22 => "F22: Composition Function 2 (N=3)",
            23 => "F23: Composition Function 3 (N=4)",
            24 => "F24: Composition Function 4 (N=4)",
            25 => "F25: Composition Function 5 (N=5)",
            26 => "F26: Composition Function 6 (N=5)",
            27 => "F27: Composition Function 7 (N=6)",
            28 => "F28: Composition Function 8 (N=6)",
            29 => "F29: Composition Function 9 (N=3)",
            30 => "F30: Composition Function 10 (N=3)",
            _  => panic!("Invalid function number for CEC2017: {}", self.func_num),
        }
    }

    fn suite_name(&self) -> &str 
    {
        "CEC 2017 Benchmark Suite"
    }

    fn optimal_value(&self) -> f64 
    {
        (self.func_num as f64) * 100.0
    }

    fn evaluate(&self, solution: &[f64]) -> f64 
    {
        assert_eq!(solution.len(), self.dim, "Input vector dimension mismatch!");

        let mut fitness: f64 = 0.0;
        let _guard = CEC17_FFI_LOCK.lock().expect("CEC2017 FFI mutex poisoned");

        unsafe 
        {
            cec17_test_func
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

        let _guard = CEC17_FFI_LOCK.lock().expect("CEC2017 FFI mutex poisoned");

        unsafe 
        {
            cec17_test_func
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