import random
import math
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris


def distance(a, b):
    total = 0
    for i in range(len(a)):
        diff = a[i] - b[i]
        total = total + diff * diff
    return math.sqrt(total)


def kmeans(x, k, max_iters=100):
    centers = []
    used_indexes = []
    while len(centers) < k:
        index = random.randint(0, len(x) - 1)
        if index not in used_indexes:
            used_indexes.append(index)
            centers.append(x[index])

    assignments = []
    for i in range(len(x)):
        assignments.append(0)

    for i in range(max_iters):
        new_assignments = []
        for j in range(len(x)):
            point = x[j]
            best_center = 0
            best_distance = distance(point, centers[0])
            for k2 in range(1, k):
                d = distance(point, centers[k2])
                if d < best_distance:
                    best_distance = d
                    best_center = k2
            new_assignments.append(best_center)

        new_centers = []
        for j in range(k):
            sum_point = []
            for l in range(len(x[0])):
                sum_point.append(0)
            count = 0
            for m in range(len(x)):
                if new_assignments[m] == j:
                    for l in range(len(x[0])):
                        sum_point[l] = sum_point[l] + x[m][l]
                    count = count + 1
            if count == 0:
                new_centers.append(centers[j])
            else:
                avg_point = []
                for l in range(len(x[0])):
                    avg_point.append(sum_point[l] / count)
                new_centers.append(avg_point)

        if new_assignments == assignments:
            centers = new_centers
            assignments = new_assignments
            break

        centers = new_centers
        assignments = new_assignments

    return assignments, centers


x, y_true = load_iris(return_X_y=True)
x_list = x.tolist()
y_list = y_true.tolist()

assignments, centers = kmeans(x_list, k=3)

cluster_to_labels = {}
for i in range(3):
    cluster_to_labels[i] = []

for i in range(len(assignments)):
    cluster_id = assignments[i]
    true_label = y_list[i]
    cluster_to_labels[cluster_id].append(true_label)

cluster_majority = {}
for i in range(3):
    labels_in_cluster = cluster_to_labels[i]
    if len(labels_in_cluster) == 0:
        cluster_majority[i] = -1
        continue
    counts = {}
    for j in range(len(labels_in_cluster)):
        label = labels_in_cluster[j]
        if label in counts:
            counts[label] = counts[label] + 1
        else:
            counts[label] = 1
    best_label = None
    best_count = -1
    for label in counts:
        if counts[label] > best_count:
            best_count = counts[label]
            best_label = label
    cluster_majority[i] = best_label

correct = 0
for i in range(len(assignments)):
    cluster_id = assignments[i]
    predicted_label = cluster_majority[cluster_id]
    true_label = y_list[i]
    if predicted_label == true_label:
        correct = correct + 1

accuracy = correct / len(assignments)

print("cluster majority labels:", cluster_majority)
print("clustering accuracy:", accuracy)

colors = ["red", "green", "blue"]
point_colors = []
for i in range(len(assignments)):
    point_colors.append(colors[assignments[i]])

x_values = []
y_values = []
for i in range(len(x_list)):
    x_values.append(x_list[i][0])
    y_values.append(x_list[i][1])

plt.scatter(x_values, y_values, c=point_colors)
plt.xlabel("sepal length")
plt.ylabel("sepal width")
plt.title("k-means clusters on iris data")
plt.show()