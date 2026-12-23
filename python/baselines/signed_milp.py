#!/usr/bin/env python3
"""Gurobi signed MinErrDGP1 MILP baseline."""

import argparse
import json
import time

import gurobipy as gp
from gurobipy import GRB

from minerr_milp import parse_instance


def solve(instance, time_limit):
    edges, n = parse_instance(instance)
    model = gp.Model("SignedMinErrDGP1")
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.MIPGap = 0
    if time_limit > 0:
        model.Params.TimeLimit = time_limit
    x = model.addVars(n, lb=-GRB.INFINITY, name="x")
    z = model.addVars(len(edges), vtype=GRB.BINARY, name="z")
    t = model.addVars(len(edges), lb=0, name="t")
    model.addConstr(x[0] == 0)
    for i, (u, v, distance) in enumerate(edges):
        residual = x[u] - x[v] - distance * (2 * z[i] - 1)
        model.addConstr(t[i] >= residual)
        model.addConstr(t[i] >= -residual)
    model.setObjective(t.sum(), GRB.MINIMIZE)
    started = time.monotonic()
    model.optimize()
    elapsed = time.monotonic() - started
    value = model.ObjVal if model.SolCount else None
    return value, elapsed, model.NodeCount, "complete" if model.Status == GRB.OPTIMAL else "timeout"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--weights", choices=("int", "real"), default="int")
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--time-limit", type=float, default=0)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.seed is not None:
        gp.setParam("Seed", args.seed)
    value, elapsed, nodes, status = solve(args.instance, args.time_limit)
    record = json.dumps({"value": value, "time": elapsed, "nodes": nodes, "status": status})
    print(record)
    if args.output:
        with open(args.output, "a", encoding="utf-8") as stream:
            stream.write(record + "\n")


if __name__ == "__main__":
    main()
