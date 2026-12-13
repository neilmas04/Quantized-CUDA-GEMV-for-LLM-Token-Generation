#include "gemv.hpp"
#include <iostream>
#include <limits>

void cpu_tests(bool parallel) {
    auto run = [parallel](const Problem& p, Vector& y) {
        if (!parallel) sequential(p, y);
        else if (parallel_gemv(p, y, 2) != 2)
            throw std::runtime_error("Expected two workers");
    };
    auto check = [&run](const Problem& p, const Vector& exact = {}) {
        Vector y(p.rows, std::numeric_limits<float>::quiet_NaN());
        run(p, y);
        verify(y, reference(p));
        if (!exact.empty() && y != exact) throw std::runtime_error("Exact case failed");
        return y;
    };
    auto y = check({3,3,{1,2,3,4,5,6,7,8,9},{1,2,3}}, {14,32,50});
    std::cout << "3x3 W=[1..9], x=[1 2 3] -> y=[" << y[0] << ' ' << y[1]
              << ' ' << y[2] << "]  PASS\n";
    check({2,3,{-1,2,3,4,-5,6},{1,-2,3}}, {4,32});
    check({2,2,{1,0,0,1},{-7,9}}, {-7,9});
    check({3,1,{0,0,0},{-2}}, {0,0,0});
    check({1,1,{-3},{4}}, {-12});
    check(make_problem(127,129));
    check(make_problem(513,1025));
    for (const Problem& p : {Problem{0,1,{},{}}, Problem{1,-1,{},{}},
                             Problem{-1,2,{},{}}, Problem{1,0,{},{}},
                             Problem{2,2,{1},{1,2}}, Problem{1,2,{1,2},{1}}}) {
        Vector output(1);
        try { run(p, output); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Accepted invalid input");
    }
    std::cout << "7 valid cases and 6 invalid inputs  PASS\n";
}

