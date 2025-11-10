import tensorflow as tf

print("TensorFlow version:", tf.__version__)

print("===================================")
# Scalar value
d0= tf.constant(1)
print("diamension is:", tf.rank(d0).numpy())  # Output: 0
print(d0)

print("===================================")
# Vector
d1= tf.constant([1.0, 2.0, 3.0])
print("diamension is:", tf.rank(d1).numpy())  # Output: 1
print(d1)

print("===================================")
# Matrix
d2= tf.constant([[1, 2, 3], [4, 5, 6]])
print("diamension is:", tf.rank(d2).numpy())  # Output: 2
print(d2)

print("===================================")
# n-D Tensor
d3= tf.constant([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
print("diamension is:", tf.rank(d3).numpy())  # Output: 3
print(d3)

print("===================================")
# variable declaration
x1 = tf.Variable(23)
x2 = tf.Variable([[1, 2, 3], [4, 5, 6]])
print("Variable x1:", x1)
print("Variable x2:", x2)
print("===================================")
# reshape
original = tf.constant([[1, 2, 3, 4], [5, 6, 7, 8]])
reshaped = tf.reshape(original, [4, 2])
print("Original tensor:")
print(original)
print("Reshaped tensor:")
print(reshaped)
print("===================================")
#declaring varable with type
var_float = tf.Variable(3.14, dtype=tf.float32)
var_int = tf.Variable(42, dtype=tf.int32)
print("Variable with float type:", var_float)
print("Variable with int type:", var_int)
print("===================================")
# slicing
tensor = tf.constant([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
sliced_tensor = tensor[1:, 1:]
print("Original tensor:")
print(tensor)
print("Sliced tensor:")
print(sliced_tensor)
print("===================================")
# basic operations
a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])
print("a + b =")
print(tf.add(a, b))
print("a - b =")
print(tf.subtract(a, b))
print("a * b =")
print(tf.multiply(a, b))
print("a / b =")
print(tf.divide(a, b))  
print("===================================")
# matrix multiplication
mat1 = tf.constant([[1, 2], [3, 4]])
mat2 = tf.constant([[5, 6], [7, 8]])
print("mat1 @ mat2 =")
print(tf.matmul(mat1, mat2))
print("===================================")
# reduce operations
tensor = tf.constant([[1, 2, 3], [4, 5, 6]])
print("Sum of all elements:", tf.reduce_sum(tensor).numpy())
print("Mean of all elements:", tf.reduce_mean(tensor).numpy())
print("Max of all elements:", tf.reduce_max(tensor).numpy())
print("===================================")
# random tensor
random_tensor = tf.random.uniform(shape=(2, 3), minval=0, maxval=10)
print("Random tensor:")
print(random_tensor)
print("===================================")
# converting numpy array to tensor
import numpy as np
np_array = np.array([[1, 2, 3], [4, 5, 6]])
tensor_from_np = tf.convert_to_tensor(np_array)
print("Tensor from numpy array:")
print(tensor_from_np)
print("===================================")
# device placement
with tf.device('/CPU:0'):
    cpu_tensor = tf.constant([[1, 2, 3], [4, 5, 6]])
    print("Tensor on CPU:")
    print(cpu_tensor)
# Note: To run on GPU, ensure TensorFlow is installed with GPU support and a compatible GPU is available.
if tf.config.list_physical_devices('GPU'):
    with tf.device('/GPU:0'):
        gpu_tensor = tf.constant([[1, 2, 3], [4, 5, 6]])
        print("Tensor on GPU:")
        print(gpu_tensor)
print("===================================")
print("===================================")
print("===================================")
print("===================================")
print("===================================")

