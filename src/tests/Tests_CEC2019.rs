#[cfg(test)]
mod tests 
{
    use ndarray::{Array1, Array2};

    use crate::algorithm_structure::{ BoundingStrategy, FitnessEvaluation, Optimize,};
    use crate::algorithms::pso_variants::{PSO_Basic::PSO, PSO_X::PSO_X};
    use crate::algorithms::sgo_variants::SGO_Basic::SGO;
    use crate::algorithms::de_variants::{DE_Basic::DE, SHADE::SHADE, MPEDE::MPEDE};
    use crate::benchmarks::CEC2019::Cec2019;
    use crate::core::problem::Problem;

    #[test]
    fn test_cec2019_all_functions_smoke() 
    {
        for func_num in 1..=10 
        {
            let problem     = Cec2019::new(func_num);
            let test_point = vec![0.5; problem.dimensions()];
            let fitness         = problem.evaluate(&test_point);

            println!("F{} ({}) -> f(0.5) = {}", func_num, problem.name(), fitness);

            assert!
            (
                fitness.is_finite(),
                "F{} returned non-finite fitness: {}",
                func_num,
                fitness
            );
            assert!
            (
                fitness >= problem.optimal_value() - 1e-9,
                "F{} returned fitness {} below theoretical optimum {}",
                func_num,
                fitness,
                problem.optimal_value()
            );
        }
    }

    #[test]
    fn test_cec2019_batch_matches_single() 
    {
        let problem = Cec2019::new(4); // 10D Shifted Rotated Rastrigin
        let dim       = problem.dimensions();
        let pop_size  = 5;

        let mut pop = Array2::<f64>::zeros((pop_size, dim));
        for i in 0..pop_size 
        {
            for d in 0..dim 
            {
                pop[[i, d]] = (i as f64 - 2.0) * 10.0 + d as f64;
            }
        }

        let mut batch_fitness = Array1::<f64>::zeros(pop_size);
        problem.evaluate_batch(&pop, &mut batch_fitness);

        for i in 0..pop_size 
        {
            let single = problem.evaluate(pop.row(i).as_slice().unwrap());
            assert!
            (
                (batch_fitness[i] - single).abs() < 1e-12,
                "Batch vs single mismatch at row {}: {} vs {}",
                i,
                batch_fitness[i],
                single
            );
        }
    }

    #[test]
    fn test_sgo_on_cec2019_f4() 
    {
        let problem = Cec2019::new(4);

        let mut sgo = SGO::new
        (
            40,
            200,
            8000,
            "SGO_CEC19_F4",
            0.2,
            BoundingStrategy::Clamping,
            &problem,
        );

        sgo.optimize(&problem);
        let best = sgo.get_best_score();
        println!("SGO best score on F4: {}", best);

        assert!(best.is_finite());
        assert!(best >= problem.optimal_value() - 1e-9);
    }

    #[test]
    fn testing_SGO_on_all_CEC2019_functions() 
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("SGO_CEC19_{}", func_num); // Store the String first

            let Np = 100; // Number of particles
            let max_iter = 1000; // Maximum number of iterations
            let max_evals = max_iter * Np; // Maximum number of fitness evaluations


            let mut sgo = SGO::new
            (
                Np,
                max_iter,
                max_evals,
                custom_name,
                0.2,
                BoundingStrategy::Clamping,
                &problem,
            );

            sgo.optimize(&problem);
            let best = sgo.get_best_score();
            println!("SGO best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }

    #[test]
    fn test_pso_on_cec2019_f4() 
    {
        let problem = Cec2019::new(4);

        let mut pso = PSO::new
        (
            40,
            200,
            8000,
            "PSO_CEC19_F4",
            0.7298,
            1.49618,
            1.49618,
            0.2,
            BoundingStrategy::Clamping,
            &problem,
        );

        pso.optimize(&problem);
        let best = pso.get_best_score();
        println!("PSO best score on F4: {}", best);

        assert!(best.is_finite());
        assert!(best >= problem.optimal_value() - 1e-9);
    }

    #[test]
    fn testing_PSO_on_all_CEC2019_functions() 
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("PSO_CEC19_{}", func_num); // Store the String first

            let Np = 100; // Number of particles
            let max_iter = 2000; // Maximum number of iterations
            let max_evals = max_iter * Np; // Maximum number of fitness evaluations

            let mut pso = PSO::new
            (
                Np,
                max_iter,
                max_evals,
                custom_name,
                0.7298,
                1.49618,
                1.49618,
                0.2,
                BoundingStrategy::Clamping,
                &problem,
            );

            pso.optimize(&problem);
            let best = pso.get_best_score();
            println!("PSO best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }

    #[test]
    fn test_de_on_cec2019_f4() 
    {
        let problem = Cec2019::new(4);

        let mut de = DE::new
        (
            40,
            200,
            8000,
            "DE_CEC19_F4",
            0.5, // Scaling factor F
            0.9, // Crossover probability CR
            BoundingStrategy::Clamping,
            &problem,
        );

        de.optimize(&problem);
        let best = de.get_best_score();
        println!("DE best score on F4: {}", best);

        assert!(best.is_finite());
        assert!(best >= problem.optimal_value() - 1e-9);
    }

    #[test]
    fn testing_DE_on_all_CEC2019_functions()
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("DE_CEC19_{}", func_num); // Store the String first

            let Np = 100; // Number of individuals
            let max_iter = 2000; // Maximum number of iterations
            let max_evals = max_iter * Np; // Maximum number of fitness evaluations

            let mut de = DE::new
            (
                Np,
                max_iter,
                max_evals,
                custom_name,
                0.5, // Scaling factor F
                0.9, // Crossover probability CR
                BoundingStrategy::Clamping,
                &problem,
            );

            de.optimize(&problem);
            let best = de.get_best_score();
            println!("DE best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }

    #[test]
    fn testing_SHADE_on_all_CEC2019_functions()
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("SHADE_CEC19_{}", func_num); // Store the String first

            let Np          = 100;              // Number of individuals
            let max_iter    = 2000;             // Maximum number of iterations
            let max_evals   = max_iter * Np;    // Maximum number of fitness evaluations
            let memory_size = 100;              // Memory size for SHADE

            let mut shade = SHADE::new
            (
                Np,
                max_iter,
                max_evals,
                custom_name,
                memory_size,
                0.5, // Scaling factor F
                0.9,   // Crossover probability CR
                BoundingStrategy::Clamping,
                &problem,
            );

            shade.optimize(&problem);
            let best = shade.get_best_score();
            println!("SHADE best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }

    #[test]
    fn testing_MPEDE_on_all_CEC2019_functions()
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("MPEDE_CEC19_{}", func_num); // Store the String first

            let Np          = 100;              // Number of individuals
            let max_iter    = 2000;             // Maximum number of iterations
            let max_evals   = max_iter * Np;    // Maximum number of fitness evaluations
            let Indicator_Ratio = 0.2;
            let Reward_Interval = 20;
            let P_Best_Ratio    = 0.05;
            let Adaptation_Rate = 0.1;
            let Archive_Rate    = 1.0;

            let mut mpede = MPEDE::new
            (
                Np,
                max_iter,
                max_evals,
                custom_name,
                Indicator_Ratio,
                Reward_Interval,
                P_Best_Ratio,   
                Adaptation_Rate,
                Archive_Rate,
                BoundingStrategy::Clamping,
                &problem,
            );

            mpede.optimize(&problem);
            let best = mpede.get_best_score();
            println!("MPEDE best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }


    #[test]
    fn testing_PSO_X_on_all_CEC2019_functions()
    {
        use crate::algorithms::pso_variants::PSO_X::Topology_Module;
        use crate::algorithms::pso_variants::PSO_X::Model_Of_Influence;
        use crate::algorithms::pso_variants::PSO_X::Inertia_Module;
        use crate::algorithms::pso_variants::PSO_X::Acceleration_Module;
        use crate::algorithms::pso_variants::PSO_X::DNPP_Module;
        use crate::algorithms::pso_variants::PSO_X::Random_Matrix_Module;
        use crate::algorithms::pso_variants::PSO_X::Velocity_Clamping;
        use crate::algorithms::pso_variants::PSO_X::PSO_X_HyperParameters;
        
        for func_num in 1..=10 
        {
            let problem     = Cec2019::new(func_num);
            let custom_name = format!("PSO_X_CEC19_{}", func_num); // Store the String first

            let Np               = 100;              // Swarm size
            let max_iter         = 2000;             // Maximum number of iterations
            let max_evals        = max_iter * Np;    // Maximum number of fitness evaluations

            let Topology            = Topology_Module::Von_Neumann;
            let Influence        = Model_Of_Influence::Best_Of_Neighborhood;
            let Inertia              = Inertia_Module::Adaptive_Velocity { w_max: 0.9, w_min: 0.4 };
            let Acceleration    = Acceleration_Module::Time_Varying 
            { 
                c1_start : 2.5, 
                c1_end   : 0.5, 
                c2_start : 0.5, 
                c2_end   : 2.5, 
            };
            let DNPP                      = DNPP_Module::Rectangular;
            let Random_Matrix    = Random_Matrix_Module::Euclidean_Rotation;
            let Velocity_Control    = Velocity_Clamping::Ratio(0.2);

            let hyper_params = PSO_X_HyperParameters::new
            (
                Topology,
                Influence,
                Inertia,
                Acceleration,
                DNPP,
                Random_Matrix,
                Velocity_Control,
            );

            let mut pso_x = PSO_X::new
            (
                Np,
                max_iter,
                max_evals,
                custom_name,
                hyper_params,
                BoundingStrategy::Clamping,
                &problem,
            );

            pso_x.optimize(&problem);
            let best = pso_x.get_best_score();
            println!("PSO_X best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }
}