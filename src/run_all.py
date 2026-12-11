# Runs the whole pipeline from the command line (same steps as the notebook, no plots).
# usage:  python src/run_all.py
import time
import messy as M

conn = M.connect()
t0 = time.perf_counter()
M.run_sql_file(conn, "schema.sql")
print("raw rows:", M.load_raw(conn))
truth = M.build_truth(conn)
print("truth versions:", truth)
M.reset_experiments(conn)
M.run_experiments(conn, truth)
M.benchmark_engines(conn)
M.benchmark_queries(conn)
print(f"done in {time.perf_counter() - t0:.0f}s")
