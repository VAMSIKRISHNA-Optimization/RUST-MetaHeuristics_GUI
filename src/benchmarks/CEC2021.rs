#![allow(non_snake_case, non_camel_case_types)]

use crate::core::problem::Problem;
use std::os::raw::c_int;
use std::sync::Mutex;

static CEC21_FFI_LOCK: Mutex<()> = Mutex::new(());

#[link(name = "cec21", kind = "static")]
unsafe extern "C"
{
    pub unsafe fn cec21_basic_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_bias_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_shift_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_rot_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_bias_shift_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_bias_rot_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_shift_rot_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
    pub unsafe fn cec21_bias_shift_rot_func(x: *const f64, f: *mut f64, nx: c_int, mx: c_int, func_num: c_int);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cec2021Variant
{
    Basic,
    Bias,
    Shift,
    Rot,
    BiasShift,
    BiasRot,
    ShiftRot,
    BiasShiftRot,
}

impl Cec2021Variant
{
    pub fn has_bias(self) -> bool
    {
        matches!
        (
            self,
            Self::Bias | Self::BiasShift | Self::BiasRot | Self::BiasShiftRot
        )
    }

    pub fn label(self) -> &'static str
    {
        match self
        {
            Self::Basic        => "Basic",
            Self::Bias         => "Bias",
            Self::Shift        => "Shift",
            Self::Rot          => "Rotated",
            Self::BiasShift    => "Bias + Shift",
            Self::BiasRot      => "Bias + Rotated",
            Self::ShiftRot     => "Shift + Rotated",
            Self::BiasShiftRot => "Bias + Shift + Rotated",
        }
    }
}

pub struct Cec2021
{
    func_num : usize, // 1 to 10
    dim      : usize, // 10 or 20
    variant  : Cec2021Variant,
    lb       : Vec<f64>,
    ub       : Vec<f64>,
}

impl Cec2021
{
    /// Creates a CEC 2021 problem using the standard full transformation (`BiasShiftRot`).
    pub fn new(func_num: usize, dim: usize) -> Self
    {
        Self::with_variant(func_num, dim, Cec2021Variant::BiasShiftRot)
    }

    /// Creates a CEC 2021 problem with a specific operator combination (`Basic`, `Shift`, `BiasShiftRot`, etc.).
    pub fn with_variant(func_num: usize, dim: usize, variant: Cec2021Variant) -> Self
    {
        assert!
        (
            (1..=10).contains(&func_num),
            "CEC2021 only has functions F1 to F10 (got {}).",
            func_num
        );
        assert!
        (
            matches!(dim, 10 | 20),
            "CEC2021 only supports dimensions 10 or 20 (got {}).",
            dim
        );

        Self
        {
            func_num,
            dim,
            variant,
            lb: vec![-100.0; dim],
            ub: vec![100.0; dim],
        }
    }

    pub fn variant(&self) -> Cec2021Variant
    {
        self.variant
    }

    unsafe fn dispatch_ffi(&self, x_ptr: *const f64, f_ptr: *mut f64, num_samples: usize)
    {
        let nx = self.dim as c_int;
        let mx = num_samples as c_int;
        let fn_id = self.func_num as c_int;

        unsafe
        {
            match self.variant
            {
                Cec2021Variant::Basic        => cec21_basic_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::Bias         => cec21_bias_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::Shift        => cec21_shift_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::Rot          => cec21_rot_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::BiasShift    => cec21_bias_shift_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::BiasRot      => cec21_bias_rot_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::ShiftRot     => cec21_shift_rot_func(x_ptr, f_ptr, nx, mx, fn_id),
                Cec2021Variant::BiasShiftRot => cec21_bias_shift_rot_func(x_ptr, f_ptr, nx, mx, fn_id),
            }
        }
    }
}

impl Problem for Cec2021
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
            1  => "F1: Bent Cigar Function",
            2  => "F2: Schwefel's Function",
            3  => "F3: Lunacek bi-Rastrigin Function",
            4  => "F4: Expanded Rosenbrock's plus Griewank's Function",
            5  => "F5: Hybrid Function 1 (N=3)",
            6  => "F6: Hybrid Function 2 (N=4)",
            7  => "F7: Hybrid Function 3 (N=5)",
            8  => "F8: Composition Function 1 (N=3)",
            9  => "F9: Composition Function 2 (N=4)",
            10 => "F10: Composition Function 3 (N=5)",
            _  => panic!("Invalid function number for CEC2021: {}", self.func_num),
        }
    }

    fn suite_name(&self) -> &str
    {
        "CEC 2021 Benchmark Suite"
    }

    fn optimal_value(&self) -> f64
    {
        if !self.variant.has_bias()
        {
            return 0.0;
        }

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
            _  => panic!("Invalid function number for CEC2021: {}", self.func_num),
        }
    }

    fn evaluate(&self, solution: &[f64]) -> f64
    {
        assert_eq!(solution.len(), self.dim, "Input vector dimension mismatch!");

        let mut fitness: f64 = 0.0;
        let _guard = CEC21_FFI_LOCK.lock().expect("CEC2021 FFI mutex poisoned");

        unsafe
        {
            self.dispatch_ffi(solution.as_ptr(), &mut fitness as *mut f64, 1);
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

        let _guard = CEC21_FFI_LOCK.lock().expect("CEC2021 FFI mutex poisoned");

        unsafe
        {
            self.dispatch_ffi(pop_slice.as_ptr(), fit_slice.as_mut_ptr(), num_samples);
        }
    }
}