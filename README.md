# CS 584 – Data Mining

## CA3 – Programming ID3

## Authors:

### Deepshan Adhikari

### deepadh@siue.edu

### Student ID: 800846035

## Project Description

This project implements the ID3 (Iterative Dichotomiser 3) decision tree algorithm in C++. The program reads training datasets in WEKA ARFF format and generates a decision tree using entropy and information gain.

The algorithm selects the attribute with the highest information gain to split the dataset and recursively builds branches until all instances in a subset belong to the same class or no attributes remain.

The generated decision tree is displayed in a structured format similar to the output produced by WEKA J48.

### Features

- Reads training datasets from ARFF files.
- Extracts attribute names, possible values, and dataset records.
- Calculates entropy for the dataset.
- Calculates information gain for available attributes.
- Selects the best attribute for splitting.
- Builds a decision tree recursively using the ID3 algorithm.
- Creates branches for each possible value of the selected attribute.
- Handles pure subsets and cases where no attributes remain.
- Uses the majority class when a leaf node is required.
- Displays the generated decision tree with proper indentation.
- Handles file-opening errors and invalid or empty datasets.

### Algorithm

The program implements the ID3 decision tree algorithm using the following steps:

1. Read the ARFF dataset and store its attributes and records.
2. Treat the last attribute as the class attribute.
3. Calculate the entropy of the current dataset.
4. Calculate information gain for each available attribute.
5. Select the attribute with the highest information gain.
6. Create branches for all possible values of the selected attribute.
7. Recursively repeat the process for each subset.
8. Stop when all instances belong to the same class or no attributes remain.
9. Display the final decision tree.

### Data Structures

The program uses three main structures:

**1. Attribute**

Stores the name of an attribute and its possible values using a vector of strings.

**2. ARFFData**

Stores the relation name, attributes, dataset records, and a Boolean flag indicating whether the file was opened successfully.

**3. TreeNode**

Represents each node in the decision tree. It stores whether the node is a leaf, the class name for leaf nodes, the splitting attribute index and name, and vectors of child nodes and their corresponding branch values.

The dataset is stored using `vector<vector<string>>`, while `map<string, int>` is used to count class frequencies during entropy and majority-class calculations.

Using vectors allows the program to handle datasets of different sizes, while the hierarchical tree structure makes recursive tree construction and traversal straightforward. However, vectors and dynamically allocated tree nodes require additional memory management, and recursive processing can become more expensive for larger or deeper datasets.

### Project Files

```text
id3-tree/
│
├── contact-lenses.arff    # Contact lenses dataset for decision tree generation
├── main.cpp               # C++ source code implementing the ID3 algorithm
├── README.md              # Project description and instructions
├── restaurant.arff        # Restaurant dataset for decision tree generation
└── weather.nominal.arff   # Weather dataset for decision tree generation
```

### Requirements

- C++ compiler supporting C++11 or later.
- GCC, Clang, or Microsoft Visual C++ 2017 or above.
- The provided ARFF dataset files.

### Compilation and Execution

**Linux / macOS (GCC)**

Compile the program:

```bash
g++ -std=c++11 main.cpp -o id3_tree
```

Run the program:

```bash
./id3_tree
```

### Input Files

The program uses the three sample datasets provided with the assignment:

| Dataset              | Attributes | Examples |
| -------------------- | ---------: | -------: |
| weather.nominal.arff |          5 |       14 |
| contact-lenses.arff  |          5 |       24 |
| restaurant.arff      |         11 |       12 |

### Program Execution

After starting the program, enter the name of an ARFF dataset when prompted:

```text
Please enter name of the data file: weather.nominal.arff
```

The program displays:

1. Number of attributes.
2. Number of examples.
3. Generated decision tree.

Each branch displays the splitting attribute and its corresponding value. Leaf nodes display the predicted class.

If the file cannot be opened or does not contain valid data, the program displays an error message and prompts the user to enter another filename.

### Performance Summary

The program was tested using all three datasets provided with the assignment.

| Dataset              | Examples | Root Splitting Attribute | Result                  |
| -------------------- | -------: | ------------------------ | ----------------------- |
| weather.nominal.arff |       14 | outlook                  | Decision tree generated |
| contact-lenses.arff  |       24 | tear-prod-rate           | Decision tree generated |
| restaurant.arff      |       12 | Pat                      | Decision tree generated |

**Observations:**

- **Weather:** The program generates a decision tree using `outlook` as the root attribute, followed by additional splits using `humidity` and `windy`.
- **Contact Lenses:** The program generates a deeper decision tree using `tear-prod-rate` as the root attribute, with further splits involving `astigmatism`, `age`, and `spectacle-prescrip`.
- **Restaurant:** The program generates a decision tree using `Pat` as the root attribute, followed by splits involving `Hun`, `Type`, and `Fri`.

The program successfully generated decision trees for all three supplied datasets during testing. The testing confirms that the implementation processes the provided datasets and produces the expected tree structure. No separate execution-time or predictive-accuracy benchmark was performed.

### Notes

- The program assumes that all attributes are nominal.
- The program assumes that the dataset contains no missing values.
- The last attribute in the ARFF file is treated as the class attribute.
- The entire dataset is used for tree construction.
- The implementation does not include a separate test dataset or pruning process.
- The generated tree may fit the training data closely and can be susceptible to overfitting.
