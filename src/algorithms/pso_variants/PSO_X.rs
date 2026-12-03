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

#[derive(Debug, Clone, Copy)]
pub enum Topology_Module 
{
    Fully_Connected,
    Ring { Radius: usize },
    Von_Neumann,
}

#[derive(Debug, Clone, Copy)]
pub enum Model_Of_Influence 
{
    Best_Of_Neighborhood,
    Fully_Informed,
}

#[derive(Debug, Clone, Copy)]
pub enum Inertia_Module 
{
    Constant(f64),
    Linear_Decreasing { w_max: f64, w_min: f64 },
    Random,
    Adaptive_Velocity { w_max: f64, w_min: f64 },
}

#[derive(Debug, Clone, Copy)]
pub enum Acceleration_Module 
{
    Constant { c1: f64, c2: f64 },
    Time_Varying { c1_start: f64, c1_end: f64, c2_start: f64, c2_end: f64 },
    Random,
}

#[derive(Debug, Clone, Copy)]
pub enum DNPP_Module 
{
    Rectangular,
    Spherical,
    Gaussian,
}

#[derive(Debug, Clone, Copy)]
pub enum Random_Matrix_Module 
{
    None,
    Diagonal,
    Euclidean_Rotation,
}

#[derive(Debug, Clone, Copy)]
pub enum Velocity_Clamping 
{
    None,
    Ratio(f64),
}

#[derive(Debug, Clone)]
pub struct PSO_X_HyperParameters 
{
    pub Topology          : Topology_Module,
    pub Influence         : Model_Of_Influence,
    pub Inertia           : Inertia_Module,
    pub Acceleration      : Acceleration_Module,
    pub DNPP              : DNPP_Module,
    pub Random_Matrix     : Random_Matrix_Module,
    pub Velocity_Control  : Velocity_Clamping,
}

impl PSO_X_HyperParameters 
{
    pub fn new
    (
        Topology: Topology_Module,
        Influence: Model_Of_Influence,
        Inertia: Inertia_Module,
        Acceleration: Acceleration_Module,
        DNPP: DNPP_Module,
        Random_Matrix: Random_Matrix_Module,
        Velocity_Control: Velocity_Clamping,
    ) -> Self 
    {
        Self 
        {
            Topology,
            Influence,
            Inertia,
            Acceleration,
            DNPP,
            Random_Matrix,
            Velocity_Control,
        }
    }

    pub fn spso_2011() -> Self 
    {
        // Standard PSO 2011 configuration inside PSO-X
        Self 
        {
            Topology         : Topology_Module::Ring { Radius: 1 },
            Influence        : Model_Of_Influence::Best_Of_Neighborhood,
            Inertia          : Inertia_Module::Constant(0.7213),
            Acceleration     : Acceleration_Module::Constant { c1: 1.1931, c2: 1.1931 },
            DNPP             : DNPP_Module::Spherical,
            Random_Matrix    : Random_Matrix_Module::None,
            Velocity_Control : Velocity_Clamping::Ratio(0.2),
        }
    }

    pub fn fips_ring() -> Self 
    {
        // Fully Informed Particle Swarm (Mendes et al.) configuration inside PSO-X
        Self 
        {
            Topology         : Topology_Module::Ring { Radius: 1 },
            Influence        : Model_Of_Influence::Fully_Informed,
            Inertia          : Inertia_Module::Constant(0.7298),
            Acceleration     : Acceleration_Module::Constant { c1: 2.05, c2: 2.05 },
            DNPP             : DNPP_Module::Rectangular,
            Random_Matrix    : Random_Matrix_Module::None,
            Velocity_Control : Velocity_Clamping::Ratio(0.2),
        }
    }

    pub fn rotated_adaptive() -> Self 
    {
        // High-performing PSO-X configuration for rotated/multimodal landscapes
        Self 
        {
            Topology         : Topology_Module::Von_Neumann,
            Influence        : Model_Of_Influence::Best_Of_Neighborhood,
            Inertia          : Inertia_Module::Adaptive_Velocity { w_max: 0.9, w_min: 0.4 },
            Acceleration     : Acceleration_Module::Time_Varying 
            {
                c1_start : 2.5,
                c1_end   : 0.5,
                c2_start : 0.5,
                c2_end   : 2.5,
            },
            DNPP             : DNPP_Module::Rectangular,
            Random_Matrix    : Random_Matrix_Module::Euclidean_Rotation,
            Velocity_Control : Velocity_Clamping::Ratio(0.2),
        }
    }
}

impl Default for PSO_X_HyperParameters 
{
    fn default() -> Self 
    {
        // Camacho-Villalón, Dorigo, & Stützle (PSO-X baseline constriction configuration)
        Self 
        {
            Topology         : Topology_Module::Fully_Connected,
            Influence        : Model_Of_Influence::Best_Of_Neighborhood,
            Inertia          : Inertia_Module::Constant(0.7298),
            Acceleration     : Acceleration_Module::Constant { c1: 1.49618, c2: 1.49618 },
            DNPP             : DNPP_Module::Rectangular,
            Random_Matrix    : Random_Matrix_Module::None,
            Velocity_Control : Velocity_Clamping::Ratio(0.2),
        }
    }
}

#[derive(Debug)]
pub struct PSO_X<T: Debug> 
{
    PSO_X_Status: AlgorithmStatus,
    CustomName: CustomName<T>,

    Basic_Tuning_Parameters: BasicTuningParameters,

    HyperParameters     : PSO_X_HyperParameters,
    Bounding_Strategy   : BoundingStrategy,

    Population      : Array2<f64>,
    Velocities      : Array2<f64>,
    Fitness_Scores  : Array1<f64>,

    pBest_Solutions : Array2<f64>,
    pBest_Scores    : Array1<f64>,

    gBest_Solution  : Array1<f64>,
    gBest_Score     : f64,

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

impl<T: Debug> PSO_X<T> 
{
    pub fn new
    (
        Np: usize,
        Ite: usize,
        NFEs: usize,
        CustomName: T,
        HyperParameters: PSO_X_HyperParameters,
        Bounding_Strategy: BoundingStrategy,
        Optimization_Problem: &dyn Problem,
    ) -> Self 
    {
        assert!(Np >= 3, "Swarm size must be at least 3 for PSO-X");
        let dim = Optimization_Problem.dimensions();

        Self 
        {
            PSO_X_Status            : AlgorithmStatus::Not_Initialized,
            Basic_Tuning_Parameters : BasicTuningParameters::new(Np, Ite, NFEs),
            CustomName              : CustomName::new(CustomName),
            HyperParameters,
            Bounding_Strategy,
            
            Population      : Array2::from_elem((Np, dim), f64::INFINITY),
            Velocities      : Array2::zeros((Np, dim)),
            Fitness_Scores  : Array1::from_elem(Np, f64::INFINITY),

            pBest_Solutions : Array2::from_elem((Np, dim), f64::INFINITY),
            pBest_Scores    : Array1::from_elem(Np, f64::INFINITY),

            gBest_Solution  : Array1::from_elem(dim, f64::INFINITY),
            gBest_Score     : f64::INFINITY,

            New_Solution    : Array1::from_elem(dim, f64::INFINITY),

            lb: Array1::from(Optimization_Problem.bounds().0.to_vec()),
            ub: Array1::from(Optimization_Problem.bounds().1.to_vec()),

            Population_Size : Np,
            Population_Index: 0,
            Dimensions      : dim,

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

    fn get_neighbors(&self, p: usize) -> Vec<usize> 
    {
        match self.HyperParameters.Topology 
        {
            Topology_Module::Fully_Connected => (0..self.Population_Size).collect(),

            Topology_Module::Ring { Radius } => 
            {
                let r = Radius.max(1);
                let mut neighbors = Vec::with_capacity(2 * r + 1);
                for offset in 0..=r 
                {
                    if offset == 0 
                    {
                        neighbors.push(p);
                    } 
                    else 
                    {
                        let left  = (p + self.Population_Size - (offset % self.Population_Size)) % self.Population_Size;
                        let right = (p + offset) % self.Population_Size;
                        neighbors.push(left);
                        if right != left 
                        {
                            neighbors.push(right);
                        }
                    }
                }
                neighbors
            }

            Topology_Module::Von_Neumann => 
            {
                let cols = (self.Population_Size as f64).sqrt().ceil() as usize;
                let rows = (self.Population_Size + cols - 1) / cols;
                let r    = p / cols;
                let c    = p % cols;

                let mut neighbors = Vec::with_capacity(5);
                neighbors.push(p);

                let candidates =
                [
                    (((r + rows - 1) % rows), c),
                    (((r + 1) % rows), c),
                    (r, ((c + cols - 1) % cols)),
                    (r, ((c + 1) % cols)),
                ];

                for (nr, nc) in candidates 
                {
                    let idx = nr * cols + nc;
                    if idx < self.Population_Size && !neighbors.contains(&idx) 
                    {
                        neighbors.push(idx);
                    }
                }
                neighbors
            }
        }
    }

    fn compute_inertia(&self, rng: &mut impl Rng) -> f64 
    {
        let progress = if self.Total_Iterations > 0 
        {
            (self.Current_Iteration as f64) / (self.Total_Iterations as f64)
        } 
        else 
        {
            0.0
        };

        match self.HyperParameters.Inertia 
        {
            Inertia_Module::Constant(w) => w,

            Inertia_Module::Linear_Decreasing { w_max, w_min } => 
            {
                w_max - (w_max - w_min) * progress
            }

            Inertia_Module::Random => 
            {
                0.5 + 0.5 * rng.r#gen::<f64>()
            }

            Inertia_Module::Adaptive_Velocity { w_max, w_min } => 
            {
                // Adjust inertia based on average normalized swarm speed
                let mut norm_speed_sum = 0.0;
                for i in 0..self.Population_Size 
                {
                    for d in 0..self.Dimensions 
                    {
                        let range = (self.ub[d] - self.lb[d]).max(1e-12);
                        norm_speed_sum += (self.Velocities[[i, d]] / range).abs();
                    }
                }
                let avg_speed = norm_speed_sum / ((self.Population_Size * self.Dimensions) as f64);
                let target_speed = (1.0 - progress) * 0.25;
                if avg_speed > target_speed 
                {
                    w_min
                } 
                else 
                {
                    w_max - (w_max - w_min) * progress
                }
            }
        }
    }

    fn compute_acceleration(&self, rng: &mut impl Rng) -> (f64, f64) 
    {
        let progress = if self.Total_Iterations > 0 
        {
            (self.Current_Iteration as f64) / (self.Total_Iterations as f64)
        } 
        else 
        {
            0.0
        };

        match self.HyperParameters.Acceleration 
        {
            Acceleration_Module::Constant { c1, c2 } => (c1, c2),

            Acceleration_Module::Time_Varying { c1_start, c1_end, c2_start, c2_end } => 
            {
                let c1 = c1_start + (c1_end - c1_start) * progress;
                let c2 = c2_start + (c2_end - c2_start) * progress;
                (c1, c2)
            }

            Acceleration_Module::Random => 
            {
                let c1 = rng.gen_range(0.5..=2.5);
                let c2 = rng.gen_range(0.5..=2.5);
                (c1, c2)
            }
        }
    }

    fn apply_random_matrix(&self, vec: &mut [f64], rng: &mut impl Rng) 
    {
        match self.HyperParameters.Random_Matrix 
        {
            Random_Matrix_Module::None => {}

            Random_Matrix_Module::Diagonal => 
            {
                for d in 0..self.Dimensions 
                {
                    vec[d] *= rng.r#gen::<f64>();
                }
            }

            Random_Matrix_Module::Euclidean_Rotation => 
            {
                if self.Dimensions >= 2 
                {
                    // O(D) orthogonal Givens rotation sweep to break coordinate-axis bias
                    for d in 0..self.Dimensions 
                    {
                        let next  = (d + 1) % self.Dimensions;
                        let theta = rng.gen_range((-PI / 4.0)..=(PI / 4.0));
                        let cos_t = theta.cos();
                        let sin_t = theta.sin();

                        let vd    = vec[d];
                        let vn    = vec[next];
                        vec[d]    = cos_t * vd - sin_t * vn;
                        vec[next] = sin_t * vd + cos_t * vn;
                    }
                }
            }
        }
    }

    fn sample_normal(rng: &mut impl Rng, mean: f64, std_dev: f64) -> f64 
    {
        let mut u1: f64 = rng.r#gen();
        while u1 <= f64::MIN_POSITIVE 
        {
            u1 = rng.r#gen();
        }
        let u2: f64 = rng.r#gen();
        let z0      = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        mean + std_dev * z0
    }
}


impl<T: Debug> Initalize for PSO_X<T> 
{
    fn initialize(&mut self, Np: usize, Dim: usize, lb: &[f64], ub: &[f64]) 
    {
        assert_eq!(lb.len(), Dim, "Length of lb must match Dimensions");
        assert_eq!(ub.len(), Dim, "Length of ub must match Dimensions");
        assert!(Np >= 3, "Swarm size must be at least 3 for PSO-X");

        self.Population_Size = Np;
        self.Dimensions      = Dim;

        self.lb = Array1::from_vec(lb.to_vec());
        self.ub = Array1::from_vec(ub.to_vec());

        self.Population      = Array2::from_elem((Np, Dim), f64::INFINITY);
        self.Velocities      = Array2::zeros((Np, Dim));
        self.Fitness_Scores  = Array1::from_elem(Np, f64::INFINITY);

        self.pBest_Solutions = Array2::from_elem((Np, Dim), f64::INFINITY);
        self.pBest_Scores    = Array1::from_elem(Np, f64::INFINITY);

        self.gBest_Solution  = Array1::from_elem(Dim, f64::INFINITY);
        self.gBest_Score     = f64::INFINITY;

        self.New_Solution    = Array1::from_elem(Dim, f64::INFINITY);

        let mut rng = rand::thread_rng();

        for p in 0..Np 
        {
            for d in 0..Dim 
            {
                let pos = rng.gen_range(self.lb[d]..=self.ub[d]);
                let span = self.ub[d] - self.lb[d];
                let vel = rng.gen_range((-0.1 * span)..=(0.1 * span));

                self.Population[[p, d]]      = pos;
                self.pBest_Solutions[[p, d]] = pos;
                self.Velocities[[p, d]]      = vel;
            }
        }

        self.PSO_X_Status = AlgorithmStatus::Initialized 
        {
            Population: Np,
            Dimensions: Dim,
        };
    }

    fn is_initalized(&self) -> bool 
    {
        return matches!(self.PSO_X_Status, AlgorithmStatus::Initialized { .. });
    }
}


impl<T: Debug> Bounding for PSO_X<T> 
{
    fn bound_clamp(&mut self) 
    {
        let p = self.Population_Index;
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] 
            {
                self.New_Solution[d]      = self.lb[d];
                self.Velocities[[p, d]]   = 0.0;
            } 
            else if val > self.ub[d] 
            {
                self.New_Solution[d]      = self.ub[d];
                self.Velocities[[p, d]]   = 0.0;
            }
        }
    }

    fn bound_reflect(&mut self, damping_factor: f64) 
    {
        let p = self.Population_Index;
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] 
            {
                self.New_Solution[d]      = self.lb[d] + (self.lb[d] - val) * damping_factor;
                self.Velocities[[p, d]]  *= -damping_factor;
            } 
            else if val > self.ub[d] 
            {
                self.New_Solution[d]      = self.ub[d] - (val - self.ub[d]) * damping_factor;
                self.Velocities[[p, d]]  *= -damping_factor;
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
        let p = self.Population_Index;
        let mut rng = rand::thread_rng();
        for d in 0..self.Dimensions 
        {
            let val = self.New_Solution[d];
            if val < self.lb[d] || val > self.ub[d] 
            {
                self.New_Solution[d]    = rng.gen_range(self.lb[d]..=self.ub[d]);
                self.Velocities[[p, d]] = 0.0;
            }
        }
    }
}


impl<T: Debug> FitnessEvaluation for PSO_X<T> 
{
    fn evaluate_fitness_entire_population_one_by_one(&mut self, problem: &dyn Problem) 
    {
        for i in 0..self.Population_Size 
        {
            let row_view = self.Population.row(i).into_owned();
            let slice    = row_view.as_slice().unwrap();

            let fitness = problem.evaluate(slice);
            self.Fitness_Scores[i] = fitness;

            // Update pBest
            if fitness < self.pBest_Scores[i] 
            {
                self.pBest_Scores[i] = fitness;
                self.pBest_Solutions
                    .row_mut(i)
                    .assign(&row_view);
            }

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


impl<T: Debug> GreedySelection for PSO_X<T> 
{
    fn greedy_selection(&mut self, new_fitness: f64, current_pbest_fitness: f64, pop_ind: usize)
    {
        // Update particle's personal best (pBest)
        if new_fitness < current_pbest_fitness 
        {
            self.pBest_Scores[pop_ind] = new_fitness;
            self.pBest_Solutions
                .row_mut(pop_ind)
                .assign(&self.New_Solution);
        }

        // Update swarm's global best (gBest)
        if new_fitness < self.gBest_Score 
        {
            self.gBest_Score = new_fitness;
            self.gBest_Solution
                .assign(&self.New_Solution);
        }
    }
}


impl<T: Debug> Optimize for PSO_X<T> 
{
    fn step(&mut self, problem: &dyn Problem) 
    {
        let mut rng = rand::thread_rng();

        if self.Current_Iteration == 0 
        {
            self.evaluate_fitness_entire_population_one_by_one(problem);
            self.Function_Evaluations += self.Population_Size;
        }

        let w        = self.compute_inertia(&mut rng);
        let (c1, c2) = self.compute_acceleration(&mut rng);

        self.Population_Index = 0;

        for p in 0..self.Population_Size 
        {
            let neighbors = self.get_neighbors(p);

            // Identify best neighbor (lBest) in particle p's neighborhood
            let mut lbest_idx   = p;
            let mut lbest_score = self.pBest_Scores[p];
            for &nb in &neighbors 
            {
                if self.pBest_Scores[nb] < lbest_score 
                {
                    lbest_score = self.pBest_Scores[nb];
                    lbest_idx   = nb;
                }
            }

            // Build cognitive & social acceleration vectors according to Model of Influence
            let mut cog_vec = vec![0.0; self.Dimensions];
            let mut soc_vec = vec![0.0; self.Dimensions];

            match self.HyperParameters.Influence 
            {
                Model_Of_Influence::Best_Of_Neighborhood => 
                {
                    for d in 0..self.Dimensions 
                    {
                        let r1: f64 = rng.r#gen();
                        let r2: f64 = rng.r#gen();
                        let x_d     = self.Population[[p, d]];

                        cog_vec[d] = c1 * r1 * (self.pBest_Solutions[[p, d]] - x_d);
                        soc_vec[d] = c2 * r2 * (self.pBest_Solutions[[lbest_idx, d]] - x_d);
                    }
                }

                Model_Of_Influence::Fully_Informed => 
                {
                    let phi       = c1 + c2;
                    let nb_weight = phi / (neighbors.len() as f64);

                    for &nb in &neighbors 
                    {
                        for d in 0..self.Dimensions 
                        {
                            let r_k: f64 = rng.r#gen();
                            let x_d      = self.Population[[p, d]];
                            soc_vec[d]  += nb_weight * r_k * (self.pBest_Solutions[[nb, d]] - x_d);
                        }
                    }
                }
            }

            // Apply Random Matrix module (None / Diagonal / Euclidean Rotation)
            self.apply_random_matrix(&mut cog_vec, &mut rng);
            self.apply_random_matrix(&mut soc_vec, &mut rng);

            // Update velocity & position via DNPP module
            match self.HyperParameters.DNPP 
            {
                DNPP_Module::Rectangular => 
                {
                    for d in 0..self.Dimensions 
                    {
                        let mut v_new = w * self.Velocities[[p, d]] + cog_vec[d] + soc_vec[d];

                        if let Velocity_Clamping::Ratio(k) = self.HyperParameters.Velocity_Control 
                        {
                            let v_max = k * (self.ub[d] - self.lb[d]);
                            v_new     = v_new.clamp(-v_max, v_max);
                        }

                        self.Velocities[[p, d]] = v_new;
                        self.New_Solution[d]    = self.Population[[p, d]] + v_new;
                    }
                }

                DNPP_Module::Spherical => 
                {
                    // SPSO-2011 hyperspherical distribution around center of gravity G_i
                    let mut center     = vec![0.0; self.Dimensions];
                    let mut radius_sq  = 0.0;
                    let mut gauss_dir  = vec![0.0; self.Dimensions];
                    let mut dir_norm_sq = 0.0;

                    for d in 0..self.Dimensions 
                    {
                        let x_d = self.Population[[p, d]];
                        let p_d = x_d + cog_vec[d];
                        let l_d = x_d + soc_vec[d];
                        let g_d = (x_d + p_d + l_d) / 3.0;

                        center[d]   = g_d;
                        let diff    = g_d - x_d;
                        radius_sq  += diff * diff;

                        let z        = Self::sample_normal(&mut rng, 0.0, 1.0);
                        gauss_dir[d] = z;
                        dir_norm_sq += z * z;
                    }

                    let radius   = radius_sq.sqrt() * rng.r#gen::<f64>().powf(1.0 / (self.Dimensions as f64));
                    let dir_norm = dir_norm_sq.sqrt().max(1e-12);

                    for d in 0..self.Dimensions 
                    {
                        let x_prime = center[d] + radius * (gauss_dir[d] / dir_norm);
                        let mut v_new = w * self.Velocities[[p, d]] + x_prime - self.Population[[p, d]];

                        if let Velocity_Clamping::Ratio(k) = self.HyperParameters.Velocity_Control 
                        {
                            let v_max = k * (self.ub[d] - self.lb[d]);
                            v_new     = v_new.clamp(-v_max, v_max);
                        }

                        self.Velocities[[p, d]] = v_new;
                        self.New_Solution[d]    = self.Population[[p, d]] + v_new;
                    }
                }

                DNPP_Module::Gaussian => 
                {
                    // Bare-Bones / Gaussian attractor sampling
                    for d in 0..self.Dimensions 
                    {
                        let p_d   = self.pBest_Solutions[[p, d]];
                        let l_d   = self.pBest_Solutions[[lbest_idx, d]];
                        let mean  = 0.5 * (p_d + l_d);
                        let sigma = (p_d - l_d).abs();

                        let sample = Self::sample_normal(&mut rng, mean, sigma);
                        let mut v_new = sample - self.Population[[p, d]];

                        if let Velocity_Clamping::Ratio(k) = self.HyperParameters.Velocity_Control 
                        {
                            let v_max = k * (self.ub[d] - self.lb[d]);
                            v_new     = v_new.clamp(-v_max, v_max);
                        }

                        self.Velocities[[p, d]] = v_new;
                        self.New_Solution[d]    = self.Population[[p, d]] + v_new;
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

            // Move particle unconditionally to new position and update pBest / gBest greedily
            let new_fitness = problem.evaluate(self.New_Solution.as_slice().unwrap());
            self.Fitness_Scores[p] = new_fitness;
            self.Population
                .row_mut(p)
                .assign(&self.New_Solution);

            self.greedy_selection(new_fitness, self.pBest_Scores[p], p);

            self.Population_Index     += 1;
            self.Function_Evaluations += 1;
        }

        self.Current_Iteration += 1;
        if self.Current_Iteration >= self.Total_Iterations 
        {
            self.PSO_X_Status = AlgorithmStatus::Completed;
        } 
        else 
        {
            self.PSO_X_Status = AlgorithmStatus::Running 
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
        return matches!(self.PSO_X_Status, AlgorithmStatus::Running { .. });
    }

    fn is_done(&self) -> bool 
    {
        return matches!(self.PSO_X_Status, AlgorithmStatus::Completed);
    }
}