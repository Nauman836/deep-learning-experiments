class Tensor {
  #data;
  constructor(data) {
    /* data:
         int or float (1 or 1.0)
         vector ([1,2,3])
         matrix ([[1,2],[3,4]])
    */
    this.#data = data;
    this.shape = this.#getShape(data);
    this.grad = 0.0;
    this._prev = [];
    this._op = "";
    this._backward = () => {};

    return this.#data;
  }
  #getShape(data) {
    if (typeof data === "number") {
      return `shape=([])`;
    }
    if (!Array.isArray(data)) {
      return `shape=([])`;
    }
    const dims = [];
    let current = data;
    while (Array.isArray(current)) {
      dims.push(current.length);
      if (current.length === 0) break;
      current = current[0];
    }
    return `shape=([${dims.join(", ")}])`;
  }
  add(other) {
    if (this.shape !== other.shape) {
      throw new Error("Shapes do not match for addition");
    }
    const resultData = this.#elementWiseOperation(this.#data, other.#data, (a, b) => a + b);
    function backword() {
      this.grad += 1.0 * out.grad;
      other.grad += 1.0 * out.grad;
    }
    return new Tensor(resultData);
  }
  sub(other) {
    if (this.shape !== other.shape) {
      throw new Error("Shapes do not match for subtraction");
    }
    const resultData = this.#elementWiseOperation(this.#data, other.#data, (a, b) => a - b);
    function backword() {
      this.grad += 1.0 * out.grad;
      other.grad += 1.0 * out.grad;
    }
    return new Tensor(resultData);
  }
  divide(other) {
    if (this.shape !== other.shape) {
      throw new Error("Shapes do not match for division");
    }
    const resultData = this.#elementWiseOperation(this.#data, other.#data, (a, b) => a / b);
    function backword() {
      this.grad += (1.0 / other.#data) * out.grad;
      other.grad += (-this.#data / (other.#data ** 2)) * out.grad;
    }
    return new Tensor(resultData);
  }
  multiply(other) {
    if (this.shape !== other.shape) {
      throw new Error("Shapes do not match for multiplication");
    }
    const resultData = this.#elementWiseOperation(this.#data, other.#data, (a, b) => a * b);
    function backword() {
      this.grad += other.#data * out.grad;
      other.grad += this.#data * out.grad;
    }
    return new Tensor(resultData);
  }
  dot(other) {
    if (this.shape.length !== 2 || other.shape.length !== 2) {
      throw new Error("Dot product requires both tensors to be matrices");
    }
    if (this.shape[1] !== other.shape[0]) {
      throw new Error("Shapes do not align for dot product");
    }
    const resultData = [];
    for (let i = 0; i < this.shape[0]; i++) {
      resultData[i] = [];
      for (let j = 0; j < other.shape[1]; j++) {
        let sum = 0;
        for (let k = 0; k < this.shape[1]; k++) {
          sum += this.#data[i][k] * other.#data[k][j];
        }
        resultData[i][j] = sum;
      }
    }
    function backword() {
      // Gradient computation for dot product can be complex and is omitted here
    }
    return new Tensor(resultData);
  }
  #elementWiseOperation(data1, data2, operation) {
    if (typeof data1 === "number" && typeof data2 === "number") {
      return operation(data1, data2);
    }
    if (Array.isArray(data1) && Array.isArray(data2)) {
      return data1.map((val, idx) => this.#elementWiseOperation(val, data2[idx], operation));
    }
    throw new Error("Data structures do not match for element-wise operation");
  }
}

const x = new Tensor([1]);
const y = new Tensor([2]);
console.log(x.add(y));