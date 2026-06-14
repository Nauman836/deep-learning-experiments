weights = [1.0, 2.0, 3.0, 4.0]
bias = 5.0

inputs = [1.0, 2.0, 3.0, 4.0]
required_output = 1.6

epochs = 34
learning_rate = 0.1

for epoch in range(epochs):
    # Forward pass
    output = sum(x*w for x, w in zip(inputs, weights)) + bias
    error = required_output - output

    # Update weights
    for j in range(len(weights)):
        weights[j] += learning_rate * error * inputs[j]

    # Update bias (ONCE per epoch)
    bias += learning_rate * error

    print(f"Epoch {epoch+1}: Output={output:.4f}, Error={error:.4f}")

# Final output
new_output = sum(x*w for x, w in zip(inputs, weights)) + bias

print("\nFinal Results")
print("Updated Weights:", weights)
print("Updated Bias:", bias)
print("New Output:", new_output)
