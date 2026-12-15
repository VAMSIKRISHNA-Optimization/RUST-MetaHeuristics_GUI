#[cfg(test)]
mod tests 
{
    use eframe::egui::debug_text::print;
    use ndarray::{Array1, Array2};

    use crate::algorithm_structure::{BoundingStrategy, Optimize, FitnessEvaluation};
    use crate::algorithms::pso_variants::{PSO_Basic::PSO, PSO_X::PSO_X};
    use crate::algorithms::sgo_variants::SGO_Basic::SGO;
    use crate::algorithms::de_variants::{DE_Basic::DE, SHADE::SHADE, MPEDE::MPEDE};
    use crate::benchmarks::CEC2017::Cec2017;
    use crate::core::problem::Problem;

    #[test]
    fn test_cec2017_all_functions_smoke_10d() 
    {
        for func_num in (1..=30).filter(|&f| f != 2)
        {
            let problem    = Cec2017::new(func_num, 10);
            let test_point = vec![0.5; problem.dimensions()];
            let fitness    = problem.evaluate(&test_point);

            println!("F{} ({}) -> f(0.5) = {}", func_num, problem.name(), fitness);

            assert!(fitness.is_finite(), "F{} returned non-finite fitness: {}", func_num, fitness);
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
    fn test_cec2017_batch_matches_single() 
    {
        let problem  = Cec2017::new(21, 10); // Composition Function 1 (tests M, OShift, and SS)
        let dim      = problem.dimensions();
        let pop_size = 5;

        let mut pop = Array2::<f64>::zeros((pop_size, dim));
        for i in 0..pop_size 
        {
            for d in 0..dim 
            {
                pop[[i, d]] = (i as f64 - 2.0) * 15.0 + d as f64;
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
    fn testing_SHADE_on_CEC2017_F1_10D() 
    {
        let problem = Cec2017::new(1, 10);

        let mut shade = SHADE::new
        (
            100,
            1000,
            100_000,
            "SHADE_CEC17_F1_10D",
            100,
            1.0,
            0.2,
            BoundingStrategy::Clamping,
            &problem,
        );

        shade.optimize(&problem);
        let best = shade.get_best_score();
        println!("SHADE best score on CEC2017 F1 (10D): {} (optimum = {})", best, problem.optimal_value());

        assert!(best.is_finite());
        assert!(best >= problem.optimal_value() - 1e-9);
    }

    #[test]
    fn testing_SGO_on_all_CEC2017_functions() 
    {
        for func_num in (1..=30).filter(|&f| f != 2) 
        {
            let problem     = Cec2017::new(func_num, 10);
            let custom_name  = format!("SGO_CEC17_{}", func_num); // Store the String first

            let Np          = 100; // Number of particles
            let max_iter    = 1000; // Maximum number of iterations
            let max_evals   = max_iter * Np; // Maximum number of fitness evaluations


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

            // println!("SGO best score on F{}: {}", func_num, best);
            // println!("Optimal  Score on F{}: {}", func_num, problem.optimal_value());
            println!("SGO best error on F{}: {}", func_num, (best - problem.optimal_value()).abs());

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }


    #[test]
    fn testing_PSO_on_all_CEC2017_functions() 
    {
        for func_num in (1..=30).filter(|&f| f != 2) 
        {
            let problem     = Cec2017::new(func_num, 10);
            let custom_name  = format!("PSO_CEC17_{}", func_num); // Store the String first

            let Np          = 100; // Number of particles
            let max_iter    = 2000; // Maximum number of iterations
            let max_evals   = max_iter * Np; // Maximum number of fitness evaluations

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
            
            
            // println!("PSO best score on F{}: {}", func_num, best);
            // println!("Optimal  Score on F{}: {}", func_num, problem.optimal_value());
            println!("PSO best error on F{}: {}", func_num, (best - problem.optimal_value()).abs());

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }


    #[test]
    fn testing_SHADE_on_all_CEC2017_functions()
    {
        for func_num in (1..=30).filter(|&f| f != 2) 
        {
            let problem    = Cec2017::new(func_num, 10); // Assuming 10 dimensions
            let custom_name = format!("SHADE_CEC17_{}", func_num); // Store the String first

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
        
            // println!("SHADE best score on F{}: {}", func_num, best);
            // println!("Optimal  Score on F{}: {}", func_num, problem.optimal_value());
            println!("SHADE best error on F{}: {}", func_num, (best - problem.optimal_value()).abs());

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }
}