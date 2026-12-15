#![allow(non_snake_case, non_camel_case_types)]

use crate::core::problem::Problem;
use std::os::raw::c_int;
use std::sync::Mutex;

static CEC20_FFI_LOCK: Mutex<()> = Mutex::new(());

#[link(name = "cec20", kind = "static")]
unsafe extern "C"
{
    pub unsafe fn cec20_test_func
    (
        x: *const f64,
        f: *mut f64,
        nx: c_int,
        mx: c_int,
        func_num: c_int,
    );
}

pub struct Cec2020
{
    func_num : usize, // 1 to 10
    dim      : usize, // Official competition: 5, 10, 15, 20 (C++ also supports 2, 30, 50, 100)
    lb       : Vec<f64>,
    ub       : Vec<f64>,
}

impl Cec2020
{
    pub fn new(func_num: usize, dim: usize) -> Self
    {
        assert!
        (
            (1..=10).contains(&func_num),
            "CEC2020 only has functions F1 to F10 (got {}).",
            func_num
        );
        assert!
        (
            matches!(dim, 2 | 5 | 10 | 15 | 20 | 30 | 50 | 100),
            "CEC2020 only supports dimensions 2, 5, 10, 15, 20, 30, 50, or 100 (got {}).",
            dim
        );
        if dim == 2
        {
            assert!
            (
                !(5..=7).contains(&func_num),
                "CEC2020 Hybrid functions (F5-F7) are not defined for dim = 2."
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

impl Problem for Cec2020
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
            2  => "F2: Shifted and Rotated Schwefel's Function",
            3  => "F3: Shifted and Rotated Lunacek bi-Rastrigin Function",
            4  => "F4: Expanded Rosenbrock's plus Griewank's Function",
            5  => "F5: Hybrid Function 1 (N=3)",
            6  => "F6: Hybrid Function 2 (N=4)",
            7  => "F7: Hybrid Function 3 (N=5)",
            8  => "F8: Composition Function 1 (N=3)",
            9  => "F9: Composition Function 2 (N=4)",
            10 => "F10: Composition Function 3 (N=5)",
            _  => panic!("Invalid function number for CEC2020: {}", self.func_num),
        }
    }

    fn suite_name(&self) -> &str
    {
        "CEC 2020 Benchmark Suite"
    }

    fn optimal_value(&self) -> f64
    {
        match self.func_num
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
            _  => panic!("Invalid function number for CEC2020: {}", self.func_num),
        }
    }

    fn evaluate(&self, solution: &[f64]) -> f64
    {
        assert_eq!(solution.len(), self.dim, "Input vector dimension mismatch!");

        let mut fitness: f64 = 0.0;
        let _guard = CEC20_FFI_LOCK.lock().expect("CEC2020 FFI mutex poisoned");

        unsafe
        {
            cec20_test_func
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

        let _guard = CEC20_FFI_LOCK.lock().expect("CEC2020 FFI mutex poisoned");

        unsafe
        {
            cec20_test_func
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