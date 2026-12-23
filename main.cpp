// CS 584 - Data Mining
// CA3 - ID3 Decision Tree Algorithm

// Author:
// Deepshan Adhikari
// deepadh@siue.edu
// Student ID: 800846035

// File: main.cpp
// Description:
// - Implements ID3 decision tree algorithm for machine learning classification.
// - Reads training data from ARFF files.
// - Builds decision tree using information gain to select splitting attributes.
// - Handles contact-lenses.arff, restaurant.arff, and weather.nominal.arff as specified.
// - Outputs decision tree in format matching WEKA's J48 output with proper indentation.

// Data Structure:
// Uses a hierarchical tree structure to represent the decision tree.
// The TreeNode struct represents each node in the tree with:
//   - isLeaf: Boolean flag indicating if node is a leaf.
//   - className: Class label for leaf nodes.
//   - attributeIndex: Index of the attribute used for splitting at internal nodes.
//   - attributeName: Name of the splitting attribute for display purposes.
//   - branches: Vector of child TreeNode pointers for each possible attribute value.
//   - branchValues: Vector of attribute values corresponding to each branch.

// Compilation Instruction:
// To compile and run this program:
// Using GCC compiler (recommended):
// Linux/Mac:
//   g++ -std=c++11 main.cpp -o id3_tree && ./id3_tree
// Windows (Command Prompt):
//   g++ -std=c++11 main.cpp -o id3_tree.exe && id3_tree.exe
// Windows (PowerShell):
//   g++ -std=c++11 main.cpp -o id3_tree.exe; .\id3_tree.exe
// Using clang (alternative compiler):
//   clang++ -std=c++11 main.cpp -o id3_tree && ./id3_tree
// Note:
// - Requires C++11 or later (uses range-based for loops).
// - In IDEs (VS Code, CLion, etc.), simply click the 'Run' or 'Play' button.
// - Make sure ARFF files are in the same directory as the executable.

#include <iostream>   // For input/output operations (cin, cout)
#include <fstream>    // For file input/output operations
#include <string>     // For using string data type
#include <vector>     // For using dynamic arrays (vectors)
#include <sstream>    // For string stream operations (splitting strings)
#include <iomanip>    // For output formatting (setw for column alignment)
#include <cmath>      // For mathematical functions like log2() used in entropy calculation
#include <map>        // For map container to count class frequencies in entropy and majority class functions

using namespace std;

// Structure to store attribute information
struct Attribute {
    string name; // Attribute name (e.g., "Alt", "Price")
    vector<string> values; // Possible values for this attribute
};

// Structure to hold all parsed ARFF data (relationName, attributes, data)
struct ARFFData {
    string relationName; // Name of the dataset
    vector<Attribute> attributes; // List of all attributes
    vector<vector<string> > data; // Actual data values (rows and columns)
    bool fileOpened; // Flag to check if file was opened successfully
};

// Decision Tree Node Structure
struct TreeNode {
    bool isLeaf;
    string className; // For leaf nodes
    int attributeIndex; // For internal nodes
    string attributeName; // Name of the attribute
    vector<TreeNode *> branches; // Child nodes for each attribute value
    vector<string> branchValues; // The attribute values corresponding to branches

    TreeNode() : isLeaf(false), attributeIndex(-1) {
    }

    ~TreeNode() {
        for (TreeNode *branch: branches) {
            delete branch;
        }
    }
};

// Remove leading/trailing spaces from a string
string trim(const string &str) {
    if (str.empty()) return str;
    size_t start = str.find_first_not_of(" \t\r\n");
    if (start == string::npos) return "";
    size_t end = str.find_last_not_of(" \t\r\n");
    return str.substr(start, end - start + 1);
}

// Parse an ARFF file and return the data structure
ARFFData parseARFF(const string &filename) {
    ARFFData arff; // Structure to hold all parsed ARFF data (relationName, attributes, data)
    ifstream file(filename); // Input file stream to read the ARFF file
    string line; // Temporary variable to store each line read from the file
    bool inData = false; // Flag to track when we're inside the @data section
    arff.fileOpened = false; // Initialize file opened flag to false (will be set to true if file opens successfully)

    // Check if file can be opened
    if (!file.is_open()) {
        return arff; // Return with fileOpened = false
    }

    arff.fileOpened = true; // File opened successfully

    // Read file line by line
    while (getline(file, line)) {
        // Skip empty lines and comments
        if (line.empty() || line[0] == '%')
            continue;

        // Convert to lowercase for checking
        string lower = line;
        for (char &c: lower) c = tolower(c);

        // Parse @relation - dataset name
        if (lower.find("@relation") == 0) {
            size_t pos = line.find(' ');
            if (pos != string::npos)
                arff.relationName = trim(line.substr(pos + 1));
        }
        // Parse @attribute - attribute definitions
        else if (lower.find("@attribute") == 0) {
            Attribute attr;

            size_t spacePos = line.find(' ');
            size_t bracePos = line.find('{', spacePos);

            if (bracePos != string::npos) {
                // Extract attribute name
                attr.name = trim(line.substr(spacePos + 1, bracePos - spacePos - 1));

                // Extract values between curly braces
                size_t closeBracePos = line.find('}', bracePos);
                string valuesStr = line.substr(bracePos + 1, closeBracePos - bracePos - 1);

                // Split values by comma
                stringstream ss(valuesStr);
                string value;
                while (getline(ss, value, ',')) {
                    attr.values.push_back(trim(value));
                }
            }

            arff.attributes.push_back(attr); // Add attribute to list
        }
        // @data marks start of actual data
        else if (lower.find("@data") == 0) {
            inData = true;
        }
        // Parse data rows
        else if (inData && !line.empty()) {
            vector<string> row;
            stringstream ss(line);
            string value;

            while (getline(ss, value, ',')) {
                row.push_back(trim(value));
            }

            if (!row.empty()) {
                arff.data.push_back(row);
            }
        }
    }

    file.close();
    return arff;
}

// Calculate entropy of a dataset
double calculateEntropy(const vector<vector<string> > &data, int classIndex) {
    if (data.empty()) return 0.0;

    map<string, int> classCounts;

    for (const auto &row: data) {
        classCounts[row[classIndex]]++;
    }

    double entropy = 0.0;
    int total = data.size();

    for (const auto &pair: classCounts) {
        double probability = (double) pair.second / total;
        entropy -= probability * log2(probability);
    }

    return entropy;
}

// Calculate information gain for an attribute
double calculateGain(const vector<vector<string> > &data,
                     int attributeIndex, int classIndex,
                     const Attribute &attr) {
    double totalEntropy = calculateEntropy(data, classIndex);
    if (totalEntropy == 0.0) return 0.0;

    int total = data.size();
    double conditionalEntropy = 0.0;

    for (const string &value: attr.values) {
        vector<vector<string> > subset;

        for (const auto &row: data) {
            if (row[attributeIndex] == value) {
                subset.push_back(row);
            }
        }

        if (!subset.empty()) {
            double weight = (double) subset.size() / total;
            conditionalEntropy += weight * calculateEntropy(subset, classIndex);
        }
    }

    return totalEntropy - conditionalEntropy;
}

// Check if all examples have the same class
bool allSameClass(const vector<vector<string> > &data, int classIndex) {
    if (data.empty()) return true;

    string firstClass = data[0][classIndex];
    for (size_t i = 1; i < data.size(); i++) {
        if (data[i][classIndex] != firstClass) {
            return false;
        }
    }
    return true;
}

// Find the most common class in the dataset
string getMostCommonClass(const vector<vector<string> > &data, int classIndex) {
    map<string, int> classCounts;

    for (const auto &row: data) {
        classCounts[row[classIndex]]++;
    }

    string mostCommon;
    int maxCount = -1;

    for (const auto &pair: classCounts) {
        if (pair.second > maxCount) {
            maxCount = pair.second;
            mostCommon = pair.first;
        }
    }

    return mostCommon;
}

// ID3 algorithm implementation
TreeNode *buildID3(const vector<vector<string> > &data,
                   const vector<Attribute> &attributes,
                   const vector<int> &availableAttributes,
                   int classIndex) {
    TreeNode *node = new TreeNode();

    // Case 1: All examples have the same class
    if (allSameClass(data, classIndex)) {
        node->isLeaf = true;
        node->className = data[0][classIndex];
        return node;
    }

    // Case 2: No attributes left to split on
    if (availableAttributes.empty()) {
        node->isLeaf = true;
        node->className = getMostCommonClass(data, classIndex);
        return node;
    }

    // Find best attribute (highest information gain)
    int bestAttribute = -1;
    double bestGain = -1.0;

    for (int attrIndex: availableAttributes) {
        double gain = calculateGain(data, attrIndex, classIndex, attributes[attrIndex]);

        if (gain > bestGain + 1e-10) {
            bestGain = gain;
            bestAttribute = attrIndex;
        }
    }

    // If no gain, return leaf with majority class
    if (bestGain <= 1e-10) {
        node->isLeaf = true;
        node->className = getMostCommonClass(data, classIndex);
        return node;
    }

    // Create internal node
    node->isLeaf = false;
    node->attributeIndex = bestAttribute;
    node->attributeName = attributes[bestAttribute].name;

    // Create remaining attributes list
    vector<int> remainingAttributes;
    for (int attrIndex: availableAttributes) {
        if (attrIndex != bestAttribute) {
            remainingAttributes.push_back(attrIndex);
        }
    }

    // Create branches for each attribute value
    for (const string &value: attributes[bestAttribute].values) {
        vector<vector<string> > subset;
        for (const auto &row: data) {
            if (row[bestAttribute] == value) {
                subset.push_back(row);
            }
        }

        node->branchValues.push_back(value);

        if (subset.empty()) {
            TreeNode *leaf = new TreeNode();
            leaf->isLeaf = true;
            leaf->className = getMostCommonClass(data, classIndex);
            node->branches.push_back(leaf);
        } else {
            node->branches.push_back(buildID3(subset, attributes, remainingAttributes, classIndex));
        }
    }

    return node;
}

// Print tree with proper indentation
void printTree(TreeNode *node, int depth) {
    if (!node) return;

    if (node->isLeaf) {
        cout << node->className;
        return;
    }

    // For each branch
    for (size_t i = 0; i < node->branches.size(); i++) {
        // Print indentation with "|" for all but the last branch at each level
        for (int j = 0; j < depth; j++) {
            cout << "|   ";
        }

        // Print attribute = value
        cout << node->attributeName << " = " << node->branchValues[i] << ": ";

        // Print the subtree
        if (node->branches[i]->isLeaf) {
            cout << node->branches[i]->className << endl;
        } else {
            cout << endl;
            printTree(node->branches[i], depth + 1);
        }
    }
}

// Print attribute and example counts
void printSummary(const ARFFData &data) {
    cout << data.attributes.size() << " attributes" << endl;
    cout << data.data.size() << " examples" << endl << endl;
}

// Main program
int main() {
    string filename;
    ARFFData data;
    bool validFile = false;

    while (!validFile) {
        cout << "Please enter name of the data file: ";
        cin >> filename;
        cout << endl;

        data = parseARFF(filename);

        if (!data.fileOpened) {
            cout << "Error: Could not open file " << filename << endl << endl;
        } else if (data.attributes.empty() || data.data.empty()) {
            cout << "No valid data found in " << filename << endl << endl;
        } else {
            validFile = true;
        }
    }

    // Print attribute and example counts
    printSummary(data);

    // Last attribute is the class
    int classIndex = data.attributes.size() - 1;

    // Prepare available attributes (all except the class attribute)
    vector<int> availableAttributes;
    for (int i = 0; i < classIndex; i++) {
        availableAttributes.push_back(i);
    }

    // Build ID3 tree
    TreeNode *tree = buildID3(data.data, data.attributes, availableAttributes, classIndex);

    // Print the tree
    printTree(tree, 0);

    cout << "\nPress any key to continue...";

    // Clear the input buffer
    cin.ignore(numeric_limits<streamsize>::max(), '\n');

    // Wait for any key press
    cin.get();

    // Clean up
    delete tree;

    return 0;
}
