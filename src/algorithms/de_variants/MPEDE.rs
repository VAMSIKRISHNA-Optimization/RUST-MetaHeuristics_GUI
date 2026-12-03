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
pub struct MPEDE_HyperParameters 
{
    Indicator_Ratio : f64,
    Reward_Interval : usize,
    P_Best_Ratio    : f64,
    Adaptation_Rate : f64,
    Archive_Rate    : f64,
}

impl MPEDE_HyperParameters 
{
    pub fn new
    (
        Indicator_Ratio: f64,
        Reward_Interval: usize,
        P_Best_Ratio: f64,
        Adaptation_Rate: f64,
        Archive_Rate: f64,
    ) -> Self 
    {
        assert!(Indicator_Ratio > 0.0 && Indicator_Ratio * 3.0 <= 1.0, "Indicator_Ratio must be in (0.0, 1/3]");
        assert!(Reward_Interval >= 1, "Reward_Interval (ng) must be at least 1 for MPEDE");
        assert!(P_Best_Ratio > 0.0 && P_Best_Ratio <= 1.0, "P_Best_Ratio must be in (0.0, 1.0]");
        assert!(Adaptation_Rate > 0.0 && Adaptation_Rate <= 1.0, "Adaptation_Rate (c) must be in (0.0, 1.0]");
        assert!(Archive_Rate >= 0.0, "Archive_Rate must be non-negative");

        Self 
        {
            Indicator_Ratio,
            Reward_Interval,
            P_Best_Ratio,
            Adaptation_Rate,
            Archive_Rate,
        }
    }
}

impl Default for MPEDE_HyperParameters 
{
    fn default() -> Self 
    {
        // Guohua Wu, Rammohan Mallipeddi, P. N. Suganthan, Rui Wang, & Huangke Chen, 2016
        Self 
        {
            Indicator_Ratio : 0.2,
            Reward_Interval : 20,
            P_Best_Ratio    : 0.05,
            Adaptation_Rate : 0.1,
            Archive_Rate    : 1.0,
        }
    }
}

#[derive(Debug)]
pub struct MPEDE<T: Debug> 
{
    MPEDE_Status: AlgorithmStatus,
    CustomName: CustomName<T>,

    Basic_Tuning_Parameters: BasicTuningParameters,

    HyperParameters     : MPEDE_HyperParameters,
    Bounding_Strategy   : BoundingStrategy,

    Population      : Array2<f64>,
    Fitness_Scores  : Array1<f64>,

    gBest_Solution  : Array1<f64>,
    gBest_Score     : f64,

    Mutant_Vector   : Array1<f64>,
    New_Solution    : Array1<f64>,

    // Per-strategy JADE parameter adaptation (0: current-to-pbest/1, 1: current-to-rand/1, 2: rand/1)
    Mu_CR               : [f64; 3],
    Mu_F                : [f64; 3],
    Delta_Fitness       : [f64; 3],
    Consumed_FEs        : [usize; 3],
    Best_Strategy_Index : usize,
    External_Archive    : Vec<Array1<f64>>,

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

impl<T: Debug> MPEDE<T> 
{
    pub fn new
    (
        Np: usize,
        Ite: usize,
        NFEs: usize,
        CustomName: T,
        Indicator_Ratio: f64,
        Reward_Interval: usize,
        P_Best_Ratio: f64,
        Adaptation_Rate: f64,
        Archive_Rate: f64,
        Bounding_Strategy: BoundingStrategy,
        Optimization_Problem: &dyn Problem,
    ) -> Self 
    {
        let hyper_params = MPEDE_HyperParameters::new
        (
            Indicator_Ratio,
            Reward_Interval,
            P_Best_Ratio,
            Adaptation_Rate,
            Archive_Rate,
        );

        let indicator_size = ((Np as f64) * hyper_params.Indicator_Ratio).round() as usize;
        assert!
        (
            indicator_size >= 4 && indicator_size * 3 <= Np,
            "Population size Np must yield at least 4 members per indicator subpopulation (e.g., Np >= 20 for Indicator_Ratio = 0.2)"
        );

        Self 
        {
            MPEDE_Status            : AlgorithmStatus::Not_Initialized,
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

            Mu_CR               : [0.5; 3],
            Mu_F                : [0.5; 3],
            Delta_Fitness       : [0.0; 3],
            Consumed_FEs        : [0; 3],
            Best_Strategy_Index : 0,
            External_Archive    : Vec::new(),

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

    pub fn get_best_strategy_index(&self) -> usize 
    {
        self.Best_Strategy_Index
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

    fn shuffle_indices(rng: &mut impl Rng, indices: &mut [usize]) 
    {
        // Fisher-Yates shuffle
        for i in (1..indices.len()).rev() 
        {
            let j = rng.gen_range(0..=i);
            indices.swap(i, j);
        }
    }
}


impl<T: Debug> Initalize for MPEDE<T> 
{
    fn initialize(&mut self, Np: usize, Dim: usize, lb: &[f64], ub: &[f64]) 
    {
        assert_eq!(lb.len(), Dim, "Length of lb must match Dimensions");
        assert_eq!(ub.len(), Dim, "Length of ub must match Dimensions");

        let indicator_size = ((Np as f64) * self.HyperParameters.Indicator_Ratio).round() as usize;
        assert!
        (
            indicator_size >= 4 && indicator_size * 3 <= Np,
            "Population size Np must yield at least 4 members per indicator subpopulation"
        );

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

        let mut rng = rand::thread_rng();

        // Reset MPEDE ensemble state
        self.Mu_CR               = [0.5; 3];
        self.Mu_F                = [0.5; 3];
        self.Delta_Fitness       = [0.0; 3];
        self.Consumed_FEs        = [0; 3];
        self.Best_Strategy_Index = rng.gen_range(0..3);
        self.External_Archive.clear();

        // Vectorized bounds initialization
        for p in 0..Np 
        {
            for d in 0..Dim 
            {
                let val = rng.gen_range(self.lb[d]..=self.ub[d]);
                self.Population[[p, d]] = val;
            }
        }

        self.MPEDE_Status = AlgorithmStatus::Initialized 
        {
            Population: Np,
            Dimensions: Dim,
        };
    }

    fn is_initalized(&self) -> bool 
    {
        return matches!(self.MPEDE_Status, AlgorithmStatus::Initialized { .. });
    }
}


impl<T: Debug> Bounding for MPEDE<T> 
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


impl<T: Debug> FitnessEvaluation for MPEDE<T> 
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


impl<T: Debug> GreedySelection for MPEDE<T> 
{
    fn greedy_selection(&mut self, new_fitness: f64, current_fitness: f64, pop_ind: usize)
    {
        // Standard DE selection: accept trial vector if better or equal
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


impl<T: Debug> Optimize for MPEDE<T> 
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

        // 1. RANDOMLY PARTITION POPULATION INTO 3 INDICATOR SUBPOPULATIONS + 1 REWARD SUBPOPULATION
        let mut shuffled: Vec<usize> = (0..self.Population_Size).collect();
        Self::shuffle_indices(&mut rng, &mut shuffled);

        let ind_size = ((self.Population_Size as f64) * self.HyperParameters.Indicator_Ratio).round() as usize;

        let mut subpops: [Vec<usize>; 3] =
        [
            shuffled[0..ind_size].to_vec(),
            shuffled[ind_size..(2 * ind_size)].to_vec(),
            shuffled[(2 * ind_size)..(3 * ind_size)].to_vec(),
        ];

        // Allocate the reward subpopulation (pop4) to the currently best-performing strategy
        subpops[self.Best_Strategy_Index].extend_from_slice(&shuffled[(3 * ind_size)..]);

        // Generational buffers for synchronous trial generation
        let mut trial_population = Array2::from_elem((self.Population_Size, self.Dimensions), f64::INFINITY);
        let mut trial_fitness    = Array1::from_elem(self.Population_Size, f64::INFINITY);
        let mut cr_values        = vec![0.0; self.Population_Size];
        let mut f_values         = vec![0.0; self.Population_Size];
        let mut member_strategy  = vec![0usize; self.Population_Size];

        self.Population_Index = 0;

        // 2. GENERATE TRIAL VECTORS FOR EACH STRATEGY SUBPOPULATION
        for strat_idx in 0..3 
        {
            let subpop     = &subpops[strat_idx];
            let subpop_len = subpop.len();

            // Pre-sort subpopulation indices for Strategy 0 (current-to-pbest/1)
            let mut sorted_subpop = subpop.clone();
            if strat_idx == 0 
            {
                sorted_subpop.sort_by(|&a, &b| self.Fitness_Scores[a].total_cmp(&self.Fitness_Scores[b]));
            }

            let p_best_count = ((self.HyperParameters.P_Best_Ratio * (subpop_len as f64)).round() as usize)
                .clamp(2, subpop_len);
            let archive_len  = self.External_Archive.len();
            let union_size   = subpop_len + archive_len;

            for local_i in 0..subpop_len 
            {
                let p = subpop[local_i];
                member_strategy[p] = strat_idx;

                // Sample CR_i ~ N(Mu_CR[strat], 0.1) clamped to [0, 1]
                let cr_i = Self::sample_normal(&mut rng, self.Mu_CR[strat_idx], 0.1).clamp(0.0, 1.0);

                // Sample F_i ~ Cauchy(Mu_F[strat], 0.1); regenerate if <= 0, clamp to 1.0
                let mut f_i = Self::sample_cauchy(&mut rng, self.Mu_F[strat_idx], 0.1);
                while f_i <= 0.0 
                {
                    f_i = Self::sample_cauchy(&mut rng, self.Mu_F[strat_idx], 0.1);
                }
                if f_i > 1.0 
                {
                    f_i = 1.0;
                }

                cr_values[p] = cr_i;
                f_values[p]  = f_i;

                match strat_idx 
                {
                    // Strategy 0: DE/current-to-pbest/1/bin (with External Archive)
                    0 => 
                    {
                        let p_best_idx = sorted_subpop[rng.gen_range(0..p_best_count)];

                        let mut r1_local = rng.gen_range(0..subpop_len);
                        while r1_local == local_i { r1_local = rng.gen_range(0..subpop_len); }
                        let r1 = subpop[r1_local];

                        let mut r2_union = rng.gen_range(0..union_size);
                        while r2_union == local_i || r2_union == r1_local 
                        {
                            r2_union = rng.gen_range(0..union_size);
                        }

                        for d in 0..self.Dimensions 
                        {
                            let x_i     = self.Population[[p, d]];
                            let x_pbest = self.Population[[p_best_idx, d]];
                            let x_r1    = self.Population[[r1, d]];
                            let x_r2    = if r2_union < subpop_len 
                            {
                                self.Population[[subpop[r2_union], d]]
                            } 
                            else 
                            {
                                self.External_Archive[r2_union - subpop_len][d]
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
                    }

                    // Strategy 1: DE/current-to-rand/1 (rotation-invariant, NO binomial crossover)
                    1 => 
                    {
                        let mut r1_local = rng.gen_range(0..subpop_len);
                        while r1_local == local_i { r1_local = rng.gen_range(0..subpop_len); }

                        let mut r2_local = rng.gen_range(0..subpop_len);
                        while r2_local == local_i || r2_local == r1_local 
                        {
                            r2_local = rng.gen_range(0..subpop_len);
                        }

                        let mut r3_local = rng.gen_range(0..subpop_len);
                        while r3_local == local_i || r3_local == r1_local || r3_local == r2_local 
                        {
                            r3_local = rng.gen_range(0..subpop_len);
                        }

                        let r1      = subpop[r1_local];
                        let r2      = subpop[r2_local];
                        let r3      = subpop[r3_local];
                        let k_i: f64 = rng.r#gen();

                        for d in 0..self.Dimensions 
                        {
                            let x_i  = self.Population[[p, d]];
                            let x_r1 = self.Population[[r1, d]];
                            let x_r2 = self.Population[[r2, d]];
                            let x_r3 = self.Population[[r3, d]];

                            self.Mutant_Vector[d] = x_i
                                                  + k_i * (x_r1 - x_i)
                                                  + f_i * (x_r2 - x_r3);
                            self.New_Solution[d]  = self.Mutant_Vector[d];
                        }
                    }

                    // Strategy 2: DE/rand/1/bin
                    _ => 
                    {
                        let mut r1_local = rng.gen_range(0..subpop_len);
                        while r1_local == local_i { r1_local = rng.gen_range(0..subpop_len); }

                        let mut r2_local = rng.gen_range(0..subpop_len);
                        while r2_local == local_i || r2_local == r1_local 
                        {
                            r2_local = rng.gen_range(0..subpop_len);
                        }

                        let mut r3_local = rng.gen_range(0..subpop_len);
                        while r3_local == local_i || r3_local == r1_local || r3_local == r2_local 
                        {
                            r3_local = rng.gen_range(0..subpop_len);
                        }

                        let r1 = subpop[r1_local];
                        let r2 = subpop[r2_local];
                        let r3 = subpop[r3_local];

                        for d in 0..self.Dimensions 
                        {
                            let x_r1 = self.Population[[r1, d]];
                            let x_r2 = self.Population[[r2, d]];
                            let x_r3 = self.Population[[r3, d]];

                            self.Mutant_Vector[d] = x_r1 + f_i * (x_r2 - x_r3);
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

                self.Consumed_FEs[strat_idx] += 1;
                self.Population_Index        += 1;
                self.Function_Evaluations    += 1;
            }
        }

        // 3. SYNCHRONOUS SELECTION, EXTERNAL ARCHIVE UPDATE, & PER-STRATEGY SUCCESS RECORDING
        let mut s_cr: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut s_f : [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        let max_archive_size = ((self.Population_Size as f64) * self.HyperParameters.Archive_Rate).round() as usize;

        for p in 0..self.Population_Size 
        {
            let strat_idx       = member_strategy[p];
            let new_fitness     = trial_fitness[p];
            let current_fitness = self.Fitness_Scores[p];

            if new_fitness < current_fitness 
            {
                let improvement = current_fitness - new_fitness;
                self.Delta_Fitness[strat_idx] += improvement;

                // Record replaced parent in external archive for Strategy 0 (current-to-pbest/1)
                if strat_idx == 0 && max_archive_size > 0 
                {
                    self.External_Archive.push(self.Population.row(p).to_owned());
                }

                s_cr[strat_idx].push(cr_values[p]);
                s_f[strat_idx].push(f_values[p]);
            }

            self.New_Solution.assign(&trial_population.row(p));
            self.greedy_selection(new_fitness, current_fitness, p);
        }

        // Trim External Archive randomly if over capacity
        while self.External_Archive.len() > max_archive_size 
        {
            let remove_idx = rng.gen_range(0..self.External_Archive.len());
            self.External_Archive.swap_remove(remove_idx);
        }

        // 4. JADE-STYLE PER-STRATEGY PARAMETER ADAPTATION
        let c = self.HyperParameters.Adaptation_Rate;
        for strat_idx in 0..3 
        {
            if !s_cr[strat_idx].is_empty() 
            {
                let mean_a_cr = s_cr[strat_idx].iter().sum::<f64>() / (s_cr[strat_idx].len() as f64);
                self.Mu_CR[strat_idx] = ((1.0 - c) * self.Mu_CR[strat_idx] + c * mean_a_cr).clamp(0.0, 1.0);
            }

            if !s_f[strat_idx].is_empty() 
            {
                let lehmer_num: f64 = s_f[strat_idx].iter().map(|&f| f * f).sum();
                let lehmer_den: f64 = s_f[strat_idx].iter().sum();
                if lehmer_den > 0.0 
                {
                    let mean_l_f = lehmer_num / lehmer_den;
                    self.Mu_F[strat_idx] = ((1.0 - c) * self.Mu_F[strat_idx] + c * mean_l_f).clamp(0.0, 1.0);
                }
            }
        }

        self.Current_Iteration += 1;

        // 5. REWARD SUBPOPULATION REALLOCATION EVERY `ng` GENERATIONS
        if self.Current_Iteration % self.HyperParameters.Reward_Interval == 0 
        {
            let mut best_strat = self.Best_Strategy_Index;
            let mut best_ratio = -1.0_f64;

            for strat_idx in 0..3 
            {
                let ratio = if self.Consumed_FEs[strat_idx] > 0 
                {
                    self.Delta_Fitness[strat_idx] / (self.Consumed_FEs[strat_idx] as f64)
                } 
                else 
                {
                    0.0
                };

                if ratio > best_ratio 
                {
                    best_ratio = ratio;
                    best_strat = strat_idx;
                }
            }

            self.Best_Strategy_Index = best_strat;
            self.Delta_Fitness       = [0.0; 3];
            self.Consumed_FEs        = [0; 3];
        }

        if self.Current_Iteration >= self.Total_Iterations 
        {
            self.MPEDE_Status = AlgorithmStatus::Completed;
        } 
        else 
        {
            self.MPEDE_Status = AlgorithmStatus::Running 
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
        return matches!(self.MPEDE_Status, AlgorithmStatus::Running { .. });
    }

    fn is_done(&self) -> bool 
    {
        return matches!(self.MPEDE_Status, AlgorithmStatus::Completed);
    }
}