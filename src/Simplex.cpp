#include "Simplex.h"

Simplex::Simplex(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, 
        const Eigen::VectorXd& c, const Eigen::VectorXd& lb, const Eigen::VectorXd& ub, const double eps) 
    : A(A.sparseView()), b(b), c_original(-c), lb_original(lb), ub_original(ub), eps(eps) {
    
    m = this->A.rows();
    n = this->A.cols();


    for (int i = 0; i < n; i++){
        nonbasic_vars.push_back(i);
    }

    for (int i = 0; i < m; i++){
        basic_vars.push_back(n-m+i);
    }


    lb_phase = lb_original;
    ub_phase = ub_original;
    c_phase = c_original;

    
    B.resize(m, m);
    for (int i = 0; i < m; i++) {
        B.col(i) = this->A.col(basic_vars[i]);
    }

    null = (double *) NULL ;

    (void) umfpack_di_symbolic (m, m, B.outerIndexPtr(), B.innerIndexPtr(), B.valuePtr(), &Symbolic, null, null);
    (void) umfpack_di_numeric (B.outerIndexPtr(), B.innerIndexPtr(), B.valuePtr(), Symbolic, &Numeric, null, null);
    
    
}


double Simplex::getObjectiveValue() const {
    return -c_original.transpose() * x;
}

void Simplex::printSolution() const {
    std::cout << "\n=== Solution ===\n";
    std::cout << "Objective value: " << getObjectiveValue() << "\n";
    std::cout << "Variables:\n";
    for (int i = 0; i < n; i++) {
        if (std::abs(x(i)) > 1e-10) {
            std::cout << "  x" << i + 1 << " = " << x(i) << "\n";
        }
    }
}

void Simplex::setInitialBasicSolution() {

    int n_nonbasic = n - m;   
    
    Eigen::VectorXd x_N(n_nonbasic);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(m, n_nonbasic);
    

    for (int i = 0; i < n_nonbasic; i++) {
        int j = nonbasic_vars[i];
        N.col(i) = A.col(j);
        
        // Determine initial value for nonbasic variable based on bounds
        if (std::isinf(ub_phase(j)) && std::isinf(lb_phase(j))) {
            // Free variable (no bounds) - set to 0
            x_N[i] = 0;
        }
        else if (std::isinf(lb_phase(j)) && !std::isinf(ub_phase(j))) {
            // Variable with only upper bound - set to upper bound
            x_N[i] = ub_phase(j);
        }
        else if (!std::isinf(lb_phase(j)) && std::isinf(ub_phase(j))) {
            // Variable with only lower bound - set to lower bound
            x_N[i] = lb_phase(j);
        }
        else if (!std::isinf(lb_phase(j)) && !std::isinf(ub_phase(j))) {
            // Variable with both bounds - set to lower bound
            x_N[i] = lb_phase(j);
        }
        else {
            // Default: set to lower bound if exists, otherwise 0
            x_N[i] = (std::isinf(lb_phase(j))) ? 0 : lb_phase(j);
        }
    }
    
    // Solve B * x_B = b - N * x_N
    Eigen::VectorXd rhs = b - N * x_N;
    Eigen::VectorXd x_B = Eigen::VectorXd::Zero(m);
    
    // Solve linear system
    Eigen::VectorXd rhs_original = rhs; // Keep original for fallback

    (void)umfpack_di_solve(UMFPACK_A, B.outerIndexPtr(), B.innerIndexPtr(), B.valuePtr(), x_B.data(), rhs.data(), Numeric, null, null);

    
    
    // Set the solution values
    x = Eigen::VectorXd::Zero(n);
    for (int i = 0; i < n_nonbasic; i++) {
        x[nonbasic_vars[i]] = x_N[i];
    }
    for (int i = 0; i < m; i++) {
        x[basic_vars[i]] = x_B[i];
    }

    
    // Check initial feasibility
    bool feasible = true;
    for (int i = 0; i < n; i++) {
        if (x(i) < lb_phase(i) - 1e-8) {
            std::cerr << "Warning: Initial solution infeasible - x" << i+1 
                        << " = " << x(i) 
                        << " < lb = " << lb_phase(i) << std::endl;
            feasible = false;
        }
        if (x(i) > ub_phase(i) + 1e-8) {
            std::cerr << "Warning: Initial solution infeasible - x" << i+1 
                        << " = " << x(i) 
                        << " > ub = " << ub_phase(i) << std::endl;
            feasible = false;
        }
    }
    
    if (feasible) {
        std::cout << "Initial basic solution is feasible.\n";
        initial_feasible = true;
    } else {
        std::cout << "Initial basic solution is infeasible. Phase 1 may be needed.\n";
        initial_feasible = false;
    }
    
}


bool Simplex::checkInitialBasicSolution(){

    double violation = 0;

    ub_phase = ub_original;
    lb_phase = lb_original;
    c_phase = c_original;


    c_phase = Eigen::VectorXd::Zero(n);

    for (int i = 0; i < m; i++){
        int j = basic_vars[i];
        if (x(j) < lb_original(j)){ // x_j is below its lower bound
            lb_phase(j) = -std::numeric_limits<double>::infinity();
            ub_phase(j) = lb_original[j];
            c_phase[j] = 1;
            violation += (lb_original[j] - x[j]);
        }
        else if (x[j] > ub_original[j]){ // x_j is above its upper bound
            ub_phase(j) = std::numeric_limits<double>::infinity();
            lb_phase(j) = ub_original(j);
            c_phase(j) = -1;
            violation += (x[j] - ub_original[j]);
        }
    }

    return violation > eps;
}


Eigen::VectorXd Simplex::BTRAN(){

    // Calculate y = c_b^T * B^-1

    Eigen::VectorXd v(m);

    for (int i = 0; i < m; ++i)
        v(i) = c_phase(basic_vars[i]);

    if (v.isZero())
        return v;

    // Apply eta matrices in reverse order
    for (int k = static_cast<int>(eta_matrix_col.size()) - 1; k >= 0; --k)
    {
        int eta = eta_matrix_col[k].first;
        const Eigen::VectorXd& E = eta_matrix_col[k].second;

        for (int j = 0; j < m; ++j)
        {
            if (j != eta)
                v(eta) -= v(j) * E(j);
        }

        v(eta) /= E(eta);
    }

    Eigen::VectorXd y(m);

    umfpack_di_solve(
        UMFPACK_At,
        B.outerIndexPtr(),
        B.innerIndexPtr(),
        B.valuePtr(),
        y.data(),
        v.data(),
        Numeric,
        nullptr,
        nullptr
    );

return y;
}


// Pricing: choose entering variable
std::pair<int, bool> Simplex::chooseEnteringVar() {
    
    // y = c_b^T * B_inv
    y = BTRAN();

    int k = n - m;
    Eigen::VectorXd reduced_costs(k);
    for (int i = 0; i < k; i++) {
        int j = nonbasic_vars[i];
        reduced_costs(i) = c_phase(j) - A.col(j).dot(y);
    }


    int entering_var = -1;
    bool has_negative_reduced_cost = false;
    

    for (int i = 0; i < k; i++) {
        
        int j = nonbasic_vars[i];

        if (reduced_costs(i) > eps and x(j) + eps < ub_original(j)) {
            if (entering_var == -1 || j < entering_var) {
                entering_var = j;
                has_negative_reduced_cost = false;
            }
        }
        else if (reduced_costs(i) < -eps and x(j) - eps > lb_phase(j)) {
            if (entering_var == -1 || j < entering_var) {
                entering_var = j;
                has_negative_reduced_cost = true;
            }
        }
    }

    // cout << "entering: " << entering_var << endl;
    // cout << "has_negative_cost: " << has_negative_reduced_cost << endl;
    
    return std::make_pair(entering_var, has_negative_reduced_cost);
}


Eigen::VectorXd Simplex::FTRAN (int entering_var){
    // calculate B*d = a
    Eigen::VectorXd v(n);

    Eigen::VectorXd entering_column = A.col(entering_var);

    (void)umfpack_di_solve(UMFPACK_A, B.outerIndexPtr(), B.innerIndexPtr(), B.valuePtr(), v.data(), entering_column.data(), Numeric, null, null);
    

    for (int k = 1; k <= static_cast<int>(eta_matrix_col.size()); k++){
        int eta = eta_matrix_col[k-1].first;
        Eigen::VectorXd E = eta_matrix_col[k-1].second;

        double p = v(eta) / E(eta);
        v(eta) = p;

        for (int j = 0; j < n; j++){
            if (j != eta)
                v(j) = v(j) - p * E(j);
        }
    }

    return v;
}

// Ratio test: choose leaving variable
std::pair<int, double> Simplex::chooseLeavingRow(int entering, bool is_negative) {

    // d = B^-1 * A_col(entering): rate of change of each basic variable per unit increase of the entering variable in the chosen direction.
    d = FTRAN(entering);

    const int signal = is_negative ? -1 : 1;
    double min_step_size = std::numeric_limits<double>::infinity();
    int leaving_var = -1;

    for (int i = 0; i < m; i++) {
        int j = basic_vars[i];
        double abs_di = std::abs(d(i));
        if (abs_di < eps) {
            continue; // x_j does not change with the entering variable, skip it
        }

        double directed_di = d(i) * -signal;
        double step_size;
        if (directed_di > eps) {
            // x_j increases toward its upper bound.
            step_size = (ub_phase(j) - x(j)) / abs_di;
        } else if (directed_di < -eps) {
            // x_j decreases toward its lower bound.
            step_size = (x(j) - lb_phase(j)) / abs_di;
        } else {
            continue; 
        }

        if (step_size < min_step_size) {
            min_step_size = step_size;
            leaving_var = j;
        } else if (step_size == min_step_size) {
            if (j < leaving_var) {
                leaving_var = j;
            }
            min_step_size = std::min(min_step_size, step_size);
        }
    }

    
    double entering_range = ub_phase(entering) - lb_phase(entering);
    if (min_step_size > entering_range + eps) {
        return std::make_pair(entering, entering_range);
    }

    if (isinf(min_step_size)) {
        return std::make_pair(-1, std::numeric_limits<double>::infinity());
    }

    return std::make_pair(leaving_var, min_step_size); // -1 if unbounded
}

void Simplex::refactorization (){
    for (int i = 0; i < m; i++)
    {
        B.col(i) = A.col(basic_vars[i]);
    }

    // delete eta matrices
    eta_matrix_col.clear();

    // delete symbolic and numeric factorization
    umfpack_di_free_symbolic(&Symbolic);
    umfpack_di_free_numeric(&Numeric);

    // create new symbolic and numeric factorization
    umfpack_di_symbolic(m, m, B.outerIndexPtr(), B.innerIndexPtr(), B.valuePtr(), &Symbolic, null, null);
    umfpack_di_numeric(B.outerIndexPtr(), B.innerIndexPtr(), B.valuePtr(), Symbolic, &Numeric, null, null);
}

// Update basis
void Simplex::updateBasis(std::pair<int, bool> entering_pair, std::pair<int, double> leaving_pair) {


    int leaving_var = leaving_pair.first;
    int entering_var = entering_pair.first;
    bool is_negative = entering_pair.second;


    int signal = is_negative ? -1 : 1;
    double min_step = leaving_pair.second;

    for (int i = 0; i < m; i++){
        x(basic_vars[i]) += min_step * -signal * d(i);
    }
    x(entering_var) += min_step * signal;

    if (entering_var == leaving_var)
        return;


    std::pair<int, Eigen::VectorXd> eta_matrix_col_entry;
    eta_matrix_col_entry.second = d;

    for (int j = 0; j < m; j++){
        if (basic_vars[j] == leaving_var){
            basic_vars[j] = entering_var;
            eta_matrix_col_entry.first = j;
            break;
        }
    }

    for (int j = 0; j < n - m; j++){
        if (nonbasic_vars[j] == entering_var){
            nonbasic_vars[j] = leaving_var;
            break;
        }
    }
    
    
    
    eta_matrix_col.push_back(eta_matrix_col_entry);
    if (eta_matrix_col.size() == 30)
    {
        refactorization();
    }
}




StepResult Simplex::iteration() {
    // Step 1: Pricing - choose entering variable
    std::pair<int, bool> entering = chooseEnteringVar();
    if (entering.first == -1) {
        return StepResult::OPTIMAL;
    }

    // Step 2: Ratio test - choose leaving variable
    std::pair<int, double> leaving_row = chooseLeavingRow(entering.first, entering.second);
    if (leaving_row.first == -1) {
        return StepResult::UNBOUNDED;
    }

    // Step 3: Update basis
    updateBasis(entering, leaving_row);
    return StepResult::CONTINUED;
}


bool Simplex::first_phase(int max_iterations = 10000) {


    setInitialBasicSolution();


    int iter = 0;
    while (checkInitialBasicSolution()) {
        if (iter >= max_iterations) {
            std::cout << "Phase 1: maximum iterations reached without finding "
                        "a feasible solution.\n";
            return false;
        }
        iter++;

        StepResult result = iteration();
        if (result == StepResult::UNBOUNDED) {
            std::cout << "Phase 1: unexpected unbounded auxiliary problem.\n";
            return false;
        }
        if (result == StepResult::OPTIMAL) {
            std::cout << "Problem is infeasible.\n";
            return false;
        }
    }
    return true;
}

void Simplex::solve() {
    const int max_iterations = 10000;

    if (!first_phase(max_iterations)) {
        return; // infeasible, or phase 1 didn't converge
    }

    // Phase 2: switch to the real objective
    lb_phase = lb_original;
    ub_phase = ub_original;
    c_phase = c_original;

    int iter = 0;
    while (iter < max_iterations) {
        iter++;
        std::cout << "Iteration: " << iter << "\n";

        StepResult result = iteration();
        if (result == StepResult::OPTIMAL) {
            std::cout << "Optimal solution found! Objective value: "
                    << getObjectiveValue() << "\n";
            return;
        }
        if (result == StepResult::UNBOUNDED) {
            std::cout << "Unbounded solution!\n";
            return;
        }

        std::cout << "Current objective value: " << getObjectiveValue() << "\n";
    }
    std::cout << "Maximum iterations reached without convergence.\n";
}