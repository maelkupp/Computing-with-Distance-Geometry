#!/usr/bin/env python3
"""Gurobi MinErrDGP1 baseline using addGenConstrAbs."""

import argparse
import json
import re
import time

import gurobipy as gp
from gurobipy import GRB


def parse_instance(path):
    edges = []
    with open(path, encoding="utf-8") as stream:
        active = False
        for line in stream:
            if "param : E : c I :=" in line:
                active = True
                continue
            if active and line.strip().startswith(";"):
                break
            if active:
                match = re.match(r"\s*(\d+)\s+(\d+)\s+([+\-0-9.eE]+)", line)
                if match:
                    edges.append((int(match.group(1)) - 1, int(match.group(2)) - 1,
                                  float(match.group(3))))
    return edges, max((max(u, v) for u, v, _ in edges), default=0)


def solve(instance, time_limit):
    edges, n = parse_instance(instance)
    model = gp.Model("MinErrDGP1")
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.MIPGap = 0
    if time_limit > 0:
        model.Params.TimeLimit = time_limit
    x = model.addVars(n, lb=-GRB.INFINITY, name="x")
    model.addConstr(x[0] == 0)
    errors = []
    for i, (u, v, distance) in enumerate(edges):
        delta = model.addVar(lb=-GRB.INFINITY)
        magnitude = model.addVar(lb=0)
        error = model.addVar(lb=0)
        model.addConstr(delta == x[u] - x[v])
        model.addGenConstrAbs(magnitude, delta)
        model.addGenConstrAbs(error, magnitude - distance)
        errors.append(error)
    model.setObjective(gp.quicksum(errors), GRB.MINIMIZE)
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
