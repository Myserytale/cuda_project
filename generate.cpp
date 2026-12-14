#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>

using namespace std;

int main(int argc, char *argv[]) {
  int n = 10;
  int m = 10;
  int k = 3;

  if (argc >= 3) {
    n = atoi(argv[1]);
    m = atoi(argv[2]);
  }
  if (argc >= 4) {
    k = atoi(argv[3]);
  }

  random_device rd;
  mt19937 gen(rd());
  uniform_int_distribution<int> dist(0, 9);

  ofstream outFile("date.txt");
  if (!outFile.is_open()) {
    cerr << "Error: Could not create date.txt\n";
    return 1;
  }

  outFile << n << " " << m << "\n";
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      if (j > 0)
        outFile << ' ';
      outFile << dist(gen);
    }
    outFile << '\n';
  }

  outFile << k << "\n";
  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      if (j > 0)
        outFile << ' ';
      outFile << dist(gen);
    }
    outFile << "\n";
  }

  outFile.close();
  cout << "Generated date.txt (" << n << "x" << m << ", k=" << k << ") successfully!" << endl;
  return 0;
}
