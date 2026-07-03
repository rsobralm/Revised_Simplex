#ifndef SIMPLEX_H
#define SIMPLEX_H

#include <stdio.h>
#include <iostream>
#include <vector>
#include <limits>

#include "Eigen/Dense"
#include "Eigen/Sparse"
#include "Eigen/src/Core/Matrix.h"

#include <suitesparse/umfpack.h>

enum class StepResult { CONTINUED, OPTIMAL, UNBOUNDED };

class Simplex {
    private:
        Eigen::SparseMatrix <double> A;
        Eigen::VectorXd b;
        Eigen::VectorXd c_original;
        Eigen::VectorXd x;
        std::vector<int> basic_vars;
        std::vector<int> nonbasic_vars;
        Eigen::SparseMatrix <double> B;
        Eigen::VectorXd lb_original;
        Eigen::VectorXd ub_original;
        Eigen::VectorXd lb_phase;
        Eigen::VectorXd ub_phase;
        Eigen::VectorXd c_phase;
        int m;
        int n;
        double eps;
        bool initial_feasible;
        Eigen::VectorXd y;  // pi vector (for pricing)
        Eigen::VectorXd d;  // direction vector
        Eigen::VectorXd x_B; // basic solution
        double *null;
        void *Symbolic;
        void *Numeric;
        std::vector<std::pair <int, Eigen::VectorXd>> eta_matrix_col;

    public:
        Simplex(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, const Eigen::VectorXd& c, const Eigen::VectorXd& lb, const Eigen::VectorXd& ub, double eps = 1e-8);


        double getObjectiveValue() const;
        void setInitialBasicSolution();
        bool checkInitialBasicSolution();
        Eigen::VectorXd BTRAN();
        std::pair<int, bool> chooseEnteringVar();
        Eigen::VectorXd FTRAN (int entering_var);
        std::pair<int, double> chooseLeavingRow(int entering, bool is_negative);
        void updateBasis(std::pair<int, bool> entering_pair, std::pair<int, double> leaving_pair);
        void refactorization();
        StepResult iteration();
        bool first_phase(int max_iterations);

        void solve();
        void printSolution() const;
};


#endif // SIMPLEX_H