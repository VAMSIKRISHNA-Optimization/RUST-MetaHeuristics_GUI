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
use std::fmt::Debug;

#[derive(Debug, Clone)]
pub struct DE_HyperParameters 
{
    Mutation_Factor : f64,
    Crossover_Rate  : f64,
}

impl DE_HyperParameters 
{
    pub fn new(Mutation_Factor: f64, Crossover_Rate: f64) -> Self 
    {
        Self 
        {
            Mutation_Factor,
            Crossover_Rate,
        }
    }
}

impl Default for DE_HyperParameters 
{
    fn default() -> Self 
    {
        // Rainer Storn & Kenneth Price, 1997 (DE/rand/1/bin)
        Self 
        {
            Mutation_Factor : 0.5,
            Crossover_Rate  : 0.9,
        }
    }
}

#[derive(Debug)]
pub struct DE<T: Debug> 
{
    DE_Status: AlgorithmStatus,
    CustomName: CustomName<T>,

    Basic_Tuning_Parameters: BasicTuningParameters,

    HyperParameters     : DE_HyperParameters,
    Bounding_Strategy   : BoundingStrategy,

    Population      : Array2<f64>,
    Fitness_Scores  : Array1<f64>,

    gBest_Solution  : Array1<f64>,
    gBest_Score     : f64,

    Mutant_Vector   : Array1<f64>,
    New_Solution    : Array1<f64>,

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

impl<T: Debug> DE<T> 
{
    pub fn new
    (
        Np: usize,
        Ite: usize,
        NFEs: usize,
        CustomName: T,
        Mutation_Factor: f64,
        Crossover_Rate: f64,
        Bounding_Strategy: BoundingStrategy,
        Optimization_Problem: &dyn Problem,
    ) -> Self 
    {
        assert!(Np >= 4, "Population size must be at least 4 for DE");
        Self 
        {
            DE_Status               : AlgorithmStatus::Not_Initialized,
            Basic_Tuning_Parameters : BasicTuningParameters::new(Np, Ite, NFEs),
            CustomName              : CustomName::new(CustomName),
            HyperParameters         : DE_HyperParameters::new
            (
                Mutation_Factor,
                Crossover_Rate,
            ),
            Bounding_Strategy       : Bounding_Strategy,
            
            Population      : Array2::from_elem((Np, Optimization_Problem.dimensions()), f64::INFINITY),
            Fitness_Scores  : Array1::from_elem(Np, f64::INFINITY),

            gBest_Solution  : Array1::from_elem(Optimization_Problem.dimensions(), f64::INFINITY),
            gBest_Score     : f64::INFINITY,

            Mutant_Vector   : Array1::from_elem(Optimization_Problem.dimensions(), f64::INFINITY),
            New_Solution    : Array1::from_elem(Optimization_Problem.dimensions(), f64::INFINITY),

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
}


impl<T: Debug> Initalize for DE<T> 
{
    fn initialize(&mut self, Np: usize, Dim: usize, lb: &[f64], ub: &[f64]) 
    {
        assert_eq!(lb.len(), Dim, "Length of lb must match Dimensions");
        assert_eq!(ub.len(), Dim, "Length of ub must match Dimensions");
        assert!(Np >= 4, "Population size must be at least 4 for DE");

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

        // Vectorized bounds initialization
        for p in 0..Np 
        {
            for d in 0..Dim 
            {
                let val = rng.gen_range(self.lb[d]..=self.ub[d]);
                self.Population[[p, d]] = val;
            }
        }

        self.DE_Status = AlgorithmStatus::Initialized 
        {
            Population: Np,
            Dimensions: Dim,
        };
    }

    fn is_initalized(&self) -> bool 
    {
        return matches!(self.DE_Status, AlgorithmStatus::Initialized { .. });
    }
}


impl<T: Debug> Bounding for DE<T> 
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


impl<T: Debug> FitnessEvaluation for DE<T> 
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


impl<T: Debug> GreedySelection for DE<T> 
{
    fn greedy_selection(&mut self, new_fitness: f64, current_fitness: f64, pop_ind: usize)
    {
        // Update the population member if the trial vector is better or equal (standard DE selection)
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


impl<T: Debug> Optimize for DE<T> 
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
        
        self.Population_Index = 0;

        for p in 0..self.Population_Size 
        {
            // Select three mutually distinct random indices different from p
            let mut r1 = rng.gen_range(0..self.Population_Size);
            while r1 == p { r1 = rng.gen_range(0..self.Population_Size); }

            let mut r2 = rng.gen_range(0..self.Population_Size);
            while r2 == p || r2 == r1 { r2 = rng.gen_range(0..self.Population_Size); }

            let mut r3 = rng.gen_range(0..self.Population_Size);
            while r3 == p || r3 == r1 || r3 == r2 { r3 = rng.gen_range(0..self.Population_Size); }

            // 1. MUTATION PHASE (DE/rand/1)
            for d in 0..self.Dimensions 
            {
                let x_r1 = self.Population[[r1, d]];
                let x_r2 = self.Population[[r2, d]];
                let x_r3 = self.Population[[r3, d]];

                self.Mutant_Vector[d] = x_r1 + self.HyperParameters.Mutation_Factor * (x_r2 - x_r3);
            }

            // 2. BINOMIAL CROSSOVER PHASE (bin)
            let j_rand = rng.gen_range(0..self.Dimensions);
            for d in 0..self.Dimensions 
            {
                let rand_cr: f64 = rng.r#gen();
                if rand_cr <= self.HyperParameters.Crossover_Rate || d == j_rand 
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

            // 3. SELECTION PHASE
            let new_fitness = problem.evaluate(self.New_Solution.as_slice().unwrap());

            self.greedy_selection(new_fitness, self.Fitness_Scores[p], p);
            self.Population_Index     += 1;
            self.Function_Evaluations += 1;
        }

        self.Current_Iteration += 1;
        if self.Current_Iteration >= self.Total_Iterations 
        {
            self.DE_Status = AlgorithmStatus::Completed;
        } 
        else 
        {
            self.DE_Status = AlgorithmStatus::Running 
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
        return matches!(self.DE_Status, AlgorithmStatus::Running { .. });
    }

    fn is_done(&self) -> bool 
    {
        return matches!(self.DE_Status, AlgorithmStatus::Completed);
    }
}