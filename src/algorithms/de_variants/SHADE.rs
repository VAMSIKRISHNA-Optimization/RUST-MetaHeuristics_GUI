#![allow(non_snake_case, non_camel_case_types)]

use crate::algorithm_structure::
{
    AlgorithmStatus, 
    BasicTuningParameters, 
    Bounding, BoundingStrategy, 
    CustomName, 
    FitnessEvaluation, 
    Initalize, Optimize,
    GreedySelection,
};
use crate::core::problem::Problem;
use ndarray::{Array1, Array2};
use rand::Rng;
use std::f64::consts::PI;
use std::fmt::Debug;

#[derive(Debug, Clone)]
pub struct SHADE_HyperParameters 
{
    Memory_Size  : usize,
    Archive_Rate : f64,
    P_Best_Max   : f64,
}

impl SHADE_HyperParameters 
{
    pub fn new(Memory_Size: usize, Archive_Rate: f64, P_Best_Max: f64) -> Self 
    {
        assert!(Memory_Size >= 1, "Memory_Size (H) must be at least 1 for SHADE");
        assert!(Archive_Rate >= 0.0, "Archive_Rate must be non-negative");
        assert!(P_Best_Max > 0.0 && P_Best_Max <= 1.0, "P_Best_Max must be in (0.0, 1.0]");

        Self 
        {
            Memory_Size,
            Archive_Rate,
            P_Best_Max,
        }
    }
}

impl Default for SHADE_HyperParameters 
{
    fn default() -> Self 
    {
        // Ryoji Tanabe & Alex Fukunaga, CEC 2013
        Self 
        {
            Memory_Size  : 100,
            Archive_Rate : 1.0,
            P_Best_Max   : 0.2,
        }
    }
}

#[derive(Debug)]
pub struct SHADE<T: Debug> 
{
    SHADE_Status: AlgorithmStatus,
    CustomName: CustomName<T>,

    Basic_Tuning_Parameters: BasicTuningParameters,

    HyperParameters     : SHADE_HyperParameters,
    Bounding_Strategy   : BoundingStrategy,

    Population      : Array2<f64>,
    Fitness_Scores  : Array1<f64>,

    gBest_Solution  : Array1<f64>,
    gBest_Score     : f64,

    Mutant_Vector   : Array1<f64>,
    New_Solution    : Array1<f64>,

    // SHADE Success-History Memory & External Archive
    Memory_CR        : Vec<f64>,
    Memory_F         : Vec<f64>,
    Memory_Index     : usize,
    External_Archive : Vec<Array1<f64>>,

    lb: Array1<f64>,
    ub: Array1<f64>,

    Population_Size  : usize,
    Population_Index : usize,
    Dimensions       : usize,

    Total_Iterations    : usize,
    Current_Iteration   : usize,

    Function_Evaluations        : usize,
    Total_Function_Evaluations  : usize,
}

impl<T: Debug> SHADE<T> 
{
    pub fn new
    (
        Np: usize,
        Ite: usize,
        NFEs: usize,
        CustomName: T,
        Memory_Size: usize,
        Archive_Rate: f64,
        P_Best_Max: f64,
        Bounding_Strategy: BoundingStrategy,
        Optimization_Problem: &dyn Problem,
    ) -> Self 
    {
        assert!(Np >= 4, "Population size must be at least 4 for SHADE");
        let hyper_params = SHADE_HyperParameters::new
        (
            Memory_Size,
            Archive_Rate,
            P_Best_Max,
        );

        Self 
        {
            SHADE_Status            : AlgorithmStatus::Not_Initialized,
            Basic_Tuning_Parameters : BasicTuningParameters::new(Np, Ite, NFEs),
            CustomName              : CustomName::new(CustomName),
            HyperParameters         : hyper_params,
            Bounding_Strategy       : Bounding_Strategy,
            
            Population      : Array2::from_elem((Np, Optimization_Problem.dimensions()), f64::INFINITY),
            Fitness_Scores  : Array1::from_elem(Np, f64::INFINITY),

            gBest_Solution  : Array1::from_elem(Optimization_Problem.dimensions(), f64::INFINITY),
            gBest_Score     : f64::INFINITY,

            Mutant_Vector   : Array1::from_elem(Optimization_Problem.dimensions(), f64::INFINITY),
            New_Solution    : Array1::from_elem(Optimization_Problem.dimensions(), f64::INFINITY),

            Memory_CR        : vec![0.5; Memory_Size],
            Memory_F         : vec![0.5; Memory_Size],
            Memory_Index     : 0,
            External_Archive : Vec::new(),

            lb: Array1::from(Optimization_Problem.bounds().0.to_vec()),
            ub: Array1::from(Optimization_Problem.bounds().1.to_vec()),

            Population_Size : Np,
            Population_Index: 0,
            Dimensions      : Optimization_Problem.dimensions(),

            Total_Iterations    : Ite,
            Current_Iteration   : 0,
            Function_Evaluations: 0,
            Total_Function_Evaluations: NFEs,
        }
    }

    pub fn get_current_iteration(&self) -> usize 
    {
        self.Current_Iteration
    }

    fn sample_normal(rng: &mut impl Rng, mean: f64, std_dev: f64) -> f64 
    {
        // Box-Muller transform
        let mut u1: f64 = rng.r#gen();
        while u1 <= f64::MIN_POSITIVE 
        {
            u1 = rng.r#gen();
        }
        let u2: f64 = rng.r#gen();
        let z0      = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        mean + std_dev * z0
    }

    fn sample_cauchy(rng: &mut impl Rng, location: f64, scale: f64) -> f64 
    {
        let mut u: f64 = rng.r#gen();
        while u <= f64::MIN_POSITIVE || u >= 1.0 - f64::EPSILON 
        {
            u = rng.r#gen();
        }
        location + scale * (PI * (u - 0.5)).tan()
    }
}


impl<T: Debug> Initalize for SHADE<T> 
{
    fn initialize(&mut self, Np: usize, Dim: usize, lb: &[f64], ub: &[f64]) 
    {
        assert_eq!(lb.len(), Dim, "Length of lb must match Dimensions");
        assert_eq!(ub.len(), Dim, "Length of ub must match Dimensions");
        assert!(Np >= 4, "Population size must be at least 4 for SHADE");

        self.Population_Size = Np;
        self.Dimensions      = Dim;

        self.lb = Array1::from_vec(lb.to_vec());
        self.ub = Array1::from_vec(ub.to_vec());

        self.Population     = Array2::from_elem((Np, Dim), f64::INFINITY);
        self.Fitness_Scores = Array1::from_elem(Np, f64::INFINITY);

        self.gBest_Solution = Array1::from_elem(Dim, f64::INFINITY);
        self.gBest_Score    = f64::INFINITY;

        self.Mutant_Vector  = Array1::from_elem(Dim, f64::INFINITY);
        self.New_Solution   = Array1::from_elem(Dim, f64::INFINITY);

        // Reset SHADE success-history memory and external archive
        self.Memory_CR        = vec![0.5; self.HyperParameters.Memory_Size];
        self.Memory_F         = vec![0.5; self.HyperParameters.Memory_Size];
        self.Memory_Index     = 0;
        self.External_Archive.clear();

        let mut rng = rand::thread_rng();

        // Vectorized bounds initialization
        for p in 0..Np 
        {
            for d in 0..Dim 
            {
                let val = rng.gen_range(self.lb[d]..=self.ub[d]);
                self.Population[[p, d]] = val;
            }
        }

        self.SHADE_Status = AlgorithmStatus::Initialized 
        {
            Population: Np,
            Dimensions: Dim,
        };
    }

    fn is_initalized(&self) -> bool 
    {
        return matches!(self.SHADE_Status, AlgorithmStatus::Initialized { .. });
    }
}


impl<T: Debug> Bounding for SHADE<T> 
{
    fn bound_clamp(&mut self) 
    {
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] 
            {
                self.New_Solution[d] = self.lb[d];
            } 
            else if val > self.ub[d] 
            {
                self.New_Solution[d] = self.ub[d];
            }
        }
    }

    fn bound_reflect(&mut self, damping_factor: f64) 
    {
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] 
            {
                self.New_Solution[d] = self.lb[d] + (self.lb[d] - val) * damping_factor;
            } 
            else if val > self.ub[d] 
            {
                self.New_Solution[d] = self.ub[d] - (val - self.ub[d]) * damping_factor;
            }
        }
    }

    fn bound_wrap(&mut self, overshoot_factor: f64) 
    {
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] 
            {
                self.New_Solution[d] =
                    self.ub[d] - (self.lb[d] - val) * overshoot_factor;
            } 
            else if val > self.ub[d] 
            {
                self.New_Solution[d] =
                    self.lb[d] + (val - self.ub[d]) * overshoot_factor;
            }
        }
    }

    fn bound_reinitalize(&mut self) 
    {
        let mut rng = rand::thread_rng();
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] || val > self.ub[d] 
            {
                self.New_Solution[d] = rng.gen_range(self.lb[d]..=self.ub[d]);
            }
        }
    }
}


impl<T: Debug> FitnessEvaluation for SHADE<T> 
{
    fn evaluate_fitness_entire_population_one_by_one(&mut self, problem: &dyn Problem) 
    {
        for i in 0..self.Population_Size 
        {
            // High-performance zero-copy row slice conversion
            let row_view = self.Population.row(i).into_owned();
            let slice    = row_view.as_slice().unwrap();

            let fitness = problem.evaluate(slice);
            self.Fitness_Scores[i] = fitness;

            // Update gBest
            if fitness < self.gBest_Score 
            {
                self.gBest_Score = fitness;
                self.gBest_Solution
                    .assign(&row_view);
            }
        }
    }

    fn evaluate_fitness_entire_population_all_at_once(&mut self, problem: &dyn Problem) 
    {
        // Execute the batch evaluation directly on the C++ side
        problem.evaluate_batch(&self.Population, &mut self.Fitness_Scores);
    }

    fn get_population_member_by_index(&self, pop_index: usize) -> &[f64] 
    {
        self.Population
            .row(pop_index)
            .to_slice()
            .expect("Row is not contiguous in memory")
    }

    fn evaluate_single_population_member(&self, problem: &dyn Problem, pop_index: usize) -> f64
    {
        problem.evaluate(self.get_population_member_by_index(pop_index))
    }

    fn get_best_score(&self) -> f64 
    {
        self.gBest_Score
    }

    fn get_best_solution(&self) -> &[f64] 
    {
        self.gBest_Solution.as_slice().unwrap()
    }
}


impl<T: Debug> GreedySelection for SHADE<T> 
{
    fn greedy_selection(&mut self, new_fitness: f64, current_fitness: f64, pop_ind: usize)
    {
        // Standard DE/SHADE selection: accept trial vector if better or equal
        if new_fitness <= current_fitness 
        {
            self.Fitness_Scores[pop_ind] = new_fitness;
            self.Population
                .row_mut(pop_ind)
                .assign(&self.New_Solution);
        } 

        // Update gBest
        if new_fitness < self.gBest_Score 
        {
            self.gBest_Score = new_fitness;
            self.gBest_Solution
                .assign(&self.New_Solution);
        }
    }
}


impl<T: Debug> Optimize for SHADE<T> 
{
    fn step(&mut self, problem: &dyn Problem) 
    {
        let mut rng = rand::thread_rng();

        // Initial population evaluation on iteration 0
        if self.Current_Iteration == 0
        {
            self.evaluate_fitness_entire_population_one_by_one(problem);
            self.Function_Evaluations += self.Population_Size;
        }

        // Rank population indices by fitness ascending for p-best selection
        let mut sorted_indices: Vec<usize> = (0..self.Population_Size).collect();
        sorted_indices.sort_by(|&a, &b| self.Fitness_Scores[a].total_cmp(&self.Fitness_Scores[b]));

        // Generational buffers so all donors come from the current generation
        let mut trial_population = Array2::from_elem((self.Population_Size, self.Dimensions), f64::INFINITY);
        let mut trial_fitness    = Array1::from_elem(self.Population_Size, f64::INFINITY);
        let mut cr_values        = vec![0.0; self.Population_Size];
        let mut f_values         = vec![0.0; self.Population_Size];

        let archive_len    = self.External_Archive.len();
        let union_size     = self.Population_Size + archive_len;
        let p_min          = 2.0 / (self.Population_Size as f64);
        let p_max          = self.HyperParameters.P_Best_Max.max(p_min);

        self.Population_Index = 0;

        // 1. PARAMETER GENERATION, MUTATION (current-to-pbest/1), & BINOMIAL CROSSOVER
        for p in 0..self.Population_Size 
        {
            let r_mem = rng.gen_range(0..self.HyperParameters.Memory_Size);

            // Sample CR_i ~ N(M_CR[r_mem], 0.1) clamped to [0, 1]
            let cr_i = Self::sample_normal(&mut rng, self.Memory_CR[r_mem], 0.1).clamp(0.0, 1.0);

            // Sample F_i ~ Cauchy(M_F[r_mem], 0.1); regenerate if <= 0, clamp to 1.0
            let mut f_i = Self::sample_cauchy(&mut rng, self.Memory_F[r_mem], 0.1);
            while f_i <= 0.0 
            {
                f_i = Self::sample_cauchy(&mut rng, self.Memory_F[r_mem], 0.1);
            }
            if f_i > 1.0 
            {
                f_i = 1.0;
            }

            cr_values[p] = cr_i;
            f_values[p]  = f_i;

            // Select p-best individual from top p_i * Np members
            let p_i = if (p_max - p_min).abs() < f64::EPSILON 
            {
                p_min
            } 
            else 
            {
                rng.gen_range(p_min..=p_max)
            };
            let p_best_count = ((p_i * (self.Population_Size as f64)).round() as usize)
                .clamp(2, self.Population_Size);
            let p_best_idx   = sorted_indices[rng.gen_range(0..p_best_count)];

            // Select r1 from Population (r1 != p)
            let mut r1 = rng.gen_range(0..self.Population_Size);
            while r1 == p { r1 = rng.gen_range(0..self.Population_Size); }

            // Select r2 from Population U Archive (r2 != p && r2 != r1)
            let mut r2 = rng.gen_range(0..union_size);
            while r2 == p || r2 == r1 { r2 = rng.gen_range(0..union_size); }

            // Mutation: v_i = x_i + F_i * (x_pbest - x_i) + F_i * (x_r1 - x_r2)
            for d in 0..self.Dimensions 
            {
                let x_i     = self.Population[[p, d]];
                let x_pbest = self.Population[[p_best_idx, d]];
                let x_r1    = self.Population[[r1, d]];
                let x_r2    = if r2 < self.Population_Size 
                {
                    self.Population[[r2, d]]
                } 
                else 
                {
                    self.External_Archive[r2 - self.Population_Size][d]
                };

                self.Mutant_Vector[d] = x_i
                                      + f_i * (x_pbest - x_i)
                                      + f_i * (x_r1 - x_r2);
            }

            // Binomial Crossover
            let j_rand = rng.gen_range(0..self.Dimensions);
            for d in 0..self.Dimensions 
            {
                let rand_cr: f64 = rng.r#gen();
                if rand_cr <= cr_i || d == j_rand 
                {
                    self.New_Solution[d] = self.Mutant_Vector[d];
                } 
                else 
                {
                    self.New_Solution[d] = self.Population[[p, d]];
                }
            }

            // Apply selected Bounding Strategy
            match self.Bounding_Strategy 
            {
                BoundingStrategy::Clamping          => self.bound_clamp(),
                BoundingStrategy::Reflecting        => self.bound_reflect(0.5),
                BoundingStrategy::Wrapping          => self.bound_wrap(1.0),
                BoundingStrategy::ReInitialization  => self.bound_reinitalize(),
                _ => self.bound_clamp(),
            }

            trial_population.row_mut(p).assign(&self.New_Solution);
            trial_fitness[p] = problem.evaluate(self.New_Solution.as_slice().unwrap());

            self.Population_Index     += 1;
            self.Function_Evaluations += 1;
        }

        // 2. SYNCHRONOUS SELECTION, ARCHIVE UPDATE, & SUCCESS RECORDING
        let mut s_cr    : Vec<f64> = Vec::new();
        let mut s_f     : Vec<f64> = Vec::new();
        let mut delta_f : Vec<f64> = Vec::new();

        let max_archive_size = ((self.Population_Size as f64) * self.HyperParameters.Archive_Rate).round() as usize;

        for p in 0..self.Population_Size 
        {
            let new_fitness     = trial_fitness[p];
            let current_fitness = self.Fitness_Scores[p];

            if new_fitness < current_fitness 
            {
                // Record replaced parent in external archive
                if max_archive_size > 0 
                {
                    self.External_Archive.push(self.Population.row(p).to_owned());
                }

                s_cr.push(cr_values[p]);
                s_f.push(f_values[p]);
                delta_f.push(current_fitness - new_fitness);
            }

            self.New_Solution.assign(&trial_population.row(p));
            self.greedy_selection(new_fitness, current_fitness, p);
        }

        // Trim External Archive by removing random elements if over capacity
        while self.External_Archive.len() > max_archive_size 
        {
            let remove_idx = rng.gen_range(0..self.External_Archive.len());
            self.External_Archive.swap_remove(remove_idx);
        }

        // 3. HISTORICAL MEMORY UPDATE (Weighted Arithmetic Mean for M_CR, Weighted Lehmer Mean for M_F)
        if !s_cr.is_empty() 
        {
            let sum_delta: f64 = delta_f.iter().sum();

            if sum_delta > 0.0 
            {
                let mut mean_wa_cr   = 0.0;
                let mut lehmer_num_f = 0.0;
                let mut lehmer_den_f = 0.0;

                for k in 0..s_cr.len() 
                {
                    let w_k       = delta_f[k] / sum_delta;
                    mean_wa_cr   += w_k * s_cr[k];
                    lehmer_num_f += w_k * s_f[k] * s_f[k];
                    lehmer_den_f += w_k * s_f[k];
                }

                self.Memory_CR[self.Memory_Index] = mean_wa_cr.clamp(0.0, 1.0);
                if lehmer_den_f > 0.0 
                {
                    self.Memory_F[self.Memory_Index] = (lehmer_num_f / lehmer_den_f).clamp(0.0, 1.0);
                }

                self.Memory_Index = (self.Memory_Index + 1) % self.HyperParameters.Memory_Size;
            }
        }

        self.Current_Iteration += 1;
        if self.Current_Iteration >= self.Total_Iterations 
        {
            self.SHADE_Status = AlgorithmStatus::Completed;
        } 
        else 
        {
            self.SHADE_Status = AlgorithmStatus::Running 
            {
                Iterations          : self.Current_Iteration,
                FunctionEvaluations : self.Function_Evaluations,
            };
        }
    }

    fn optimize(&mut self, problem: &dyn Problem) 
    {
        if !self.is_initalized() 
        {
            let dim      = problem.dimensions();
            let (lb, ub) = problem.bounds();
            self.Population_Index = 0;
            self.initialize(self.Population_Size, dim, lb, ub);
        }

        while !self.is_done() 
        {
            self.step(problem);
        }
    }

    fn is_running(&self) -> bool 
    {
        return matches!(self.SHADE_Status, AlgorithmStatus::Running { .. });
    }

    fn is_done(&self) -> bool 
    {
        return matches!(self.SHADE_Status, AlgorithmStatus::Completed);
    }
}