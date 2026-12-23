cmake_minimum_required(VERSION 3.16)
project(ComputingWithDistanceGeometry LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

add_library(dgp_core src/core/dgp.cpp src/core/geometry.cpp)
target_include_directories(dgp_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/core")

function(add_dgp_app target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE dgp_core)
endfunction()

add_dgp_app(greedy_packing_cycle_lb src/bounds/greedy_packing_cycle_LB.cpp)
add_dgp_app(minerr_cycles_lb src/bounds/minErrDGP1_cycles_LB.cpp)
add_dgp_app(relax_gen2dembedding src/heuristics/relax_gen2Dembedding.cpp)
add_dgp_app(cheap_minerr_ub src/heuristics/cheap_minErrDGP1_UB.cpp)
add_dgp_app(cheap_minerr_ub_from_embedding src/heuristics/cheap_minErrDGP1_UB_from_embedding.cpp)
add_dgp_app(minerr_ub_discrete src/heuristics/minErrDGP1_UB.cpp)
add_dgp_app(minerr_ub_directed src/heuristics/dir_minErrDGP1_UB.cpp)

add_library(dgp_bnb_bounds src/bnb/bnb_bounds.cpp)
target_include_directories(dgp_bnb_bounds PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/bnb")

set(GUROBI_HOME "$ENV{GUROBI_HOME}" CACHE PATH "Gurobi installation directory")
if(GUROBI_HOME)
    find_path(GUROBI_INCLUDE_DIR gurobi_c++.h PATHS "${GUROBI_HOME}/include" NO_DEFAULT_PATH)
    find_library(GUROBI_CXX_LIBRARY NAMES gurobi_c++ PATHS "${GUROBI_HOME}/lib" NO_DEFAULT_PATH)
    file(GLOB GUROBI_CANDIDATE_LIBRARIES "${GUROBI_HOME}/lib/libgurobi*.so" "${GUROBI_HOME}/lib/libgurobi*.dylib")
    set(GUROBI_C_LIBRARY "")
    foreach(candidate IN LISTS GUROBI_CANDIDATE_LIBRARIES)
        if(NOT candidate MATCHES "gurobi_c\\+\\+")
            set(GUROBI_C_LIBRARY "${candidate}")
            break()
        endif()
    endforeach()
    if(GUROBI_INCLUDE_DIR AND GUROBI_CXX_LIBRARY AND GUROBI_C_LIBRARY)
        add_executable(dgp_bnb apps/bnb_main.cpp src/bnb/dgp_bnb.cpp)
        target_include_directories(dgp_bnb PRIVATE "${GUROBI_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
        target_link_libraries(dgp_bnb PRIVATE dgp_bnb_bounds "${GUROBI_CXX_LIBRARY}" "${GUROBI_C_LIBRARY}")
    else()
        message(WARNING "GUROBI_HOME was set, but its C++ header/libraries were not all found; dgp_bnb is disabled.")
    endif()
else()
    message(STATUS "GUROBI_HOME is unset; dgp_bnb is disabled. All non-Gurobi tools remain available.")
endif()

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME smoke
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.py"
                    "$<TARGET_FILE:greedy_packing_cycle_lb>"
                    "$<TARGET_FILE:minerr_cycles_lb>"
                    "$<TARGET_FILE:cheap_minerr_ub>"
                    "$<TARGET_FILE:minerr_ub_discrete>"
                    "$<TARGET_FILE:minerr_ub_directed>"
                    "$<TARGET_FILE:cheap_minerr_ub_from_embedding>")
        add_test(NAME python_smoke
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_generators.py")
    endif()
    add_executable(bnb_bounds_smoke tests/bnb_bounds.cpp)
    target_link_libraries(bnb_bounds_smoke PRIVATE dgp_bnb_bounds)
    add_test(NAME bnb_bounds_smoke COMMAND bnb_bounds_smoke)
    if(TARGET dgp_bnb AND Python3_Interpreter_FOUND)
        add_test(NAME bnb_regression
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/bnb_regression.py"
                    "$<TARGET_FILE:dgp_bnb>")
    endif()
endif()
