"""
Lab 11 Task 1:
Change the inspection cost to Rs 40,000. Find the new threshold and
check whether the model still beats inspecting everything.
"""

from common import best_threshold, cv_probs, split_xy, total_cost, tuned_gb


def main():
    X_train, X_test, y_train, y_test = split_xy()
    best = tuned_gb()
    p_cv = cv_probs()
    inspect = 40_000

    threshold, train_cost = best_threshold(y_train, p_cv, inspect=inspect)
    p_test = best.predict_proba(X_test)[:, 1]
    model_cost = total_cost(y_test, p_test, threshold, inspect=inspect)
    inspect_all = len(y_test) * inspect
    never = int(y_test.sum()) * 200_000

    print("=== Task 1: inspection cost Rs 40,000 ===")
    print(f"New cheapest threshold = {threshold:.2f}")
    print(f"Train CV cost at that threshold = Rs {train_cost:,}")
    print("Test cost:")
    print(f"  Model, {threshold:.2f}         Rs {model_cost:>10,}")
    print(f"  Inspect everything  Rs {inspect_all:>10,}")
    print(f"  Never inspect       Rs {never:>10,}")
    if model_cost < inspect_all:
        print("Comment: the model still beats inspecting everything.")
    else:
        print("Comment: the model no longer beats inspecting everything.")


if __name__ == "__main__":
    main()
