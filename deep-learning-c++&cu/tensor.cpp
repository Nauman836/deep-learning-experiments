#include <iostream>
#include <vector>

class Tensor {
public:
    std::vector<float> data;
    std::vector<int> shape;

    Tensor(std::vector<float> data, std::vector<int> shape)
        : data(data), shape(shape) {}

    void printShape() {
        std::cout << "Shape: (";
        for (size_t i = 0; i < shape.size(); i++) {
            std::cout << shape[i];
            if (i + 1 < shape.size()) std::cout << ", ";
        }
        std::cout << ")\n";
    }
};

int main() {
    Tensor t(
        {1, 2},
        {3, 4}
    );
    t.printShape();
}