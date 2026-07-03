#include <iostream>
#include "mpsReader.h"
#include "Simplex.h"




int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <mps_file>\n";
        return 1;
    }
    
    try {
        std::string mps_path = argv[1];

        mpsReader mps;
        mps.read(mps_path, 0);
        
        std::cout << "Problem loaded successfully!\n";
        std::cout << "Matrix A dimensions: " << mps.A.rows() << " x " << mps.A.cols() << "\n";
        std::cout << "Vector b size: " << mps.b.size() << "\n";
        std::cout << "Vector c size: " << mps.c.size() << "\n";
        std::cout << "Vector lb size: " << mps.lb.size() << "\n";
        std::cout << "Vector ub size: " << mps.ub.size() << "\n";

        if (mps.A.rows() <= 10 && mps.A.cols() <= 10) {
            std::cout << "\nOriginal A:\n" << mps.A << std::endl;
            std::cout << "b:\n" << mps.b << std::endl;
            std::cout << "c:\n" << mps.c << std::endl;

        }

        
        Simplex simplex(mps.A, mps.b, mps.c, mps.lb, mps.ub);
        simplex.solve();
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}