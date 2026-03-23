def explain(x, x_new, columns):
    changes = []
    for i in range(len(x)):
        if x[i] != x_new[i]:
            changes.append(f"{columns[i]}: {x[i]} → {x_new[i]}")
    return changes