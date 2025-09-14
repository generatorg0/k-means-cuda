#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <limits>
#include <chrono>
#include <random>

using namespace std;

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        cout << "Usage: kmeans_cpu <datafile> <K> [max_iter]\n";
        return 1;
    }
    string filename = argv[1];
    int K = stoi(argv[2]);
    int maxIter = 100;
    if (argc > 3)
        maxIter = stoi(argv[3]);

    ifstream fin(filename);
    if (!fin)
    {
        cerr << "Error opening file " << filename << endl;
        return 1;
    }

    vector<float> points;
    string line;
    int D = 0;
    // Read first line to get dimension D
    if (getline(fin, line))
    {
        istringstream iss(line);
        float val;
        while (iss >> val)
        {
            points.push_back(val);
            D++;
        }
    }
    // Read remaining lines
    while (getline(fin, line))
    {
        istringstream iss(line);
        for (int d = 0; d < D; ++d)
        {
            float val;
            iss >> val;
            points.push_back(val);
        }
    }
    fin.close();

    int N = points.size() / D;
    if (K <= 0 || K > N)
    {
        cerr << "Invalid K: " << K << endl;
        return 1;
    }

    vector<float> centroids(K * D);
    vector<float> newCentroids(K * D);
    vector<int> labels(N);
    vector<int> counts(K);

    // Initialize centroids to K random points
    mt19937 gen(0);
    vector<int> indices(N);
    for (int i = 0; i < N; ++i)
        indices[i] = i;
    shuffle(indices.begin(), indices.end(), gen);
    for (int i = 0; i < K; ++i)
    {
        int idx = indices[i];
        for (int d = 0; d < D; ++d)
        {
            centroids[i * D + d] = points[idx * D + d];
        }
    }

    auto t1 = chrono::high_resolution_clock::now();
    for (int iter = 0; iter < maxIter; ++iter)
    {
        bool changed = false;
        // Assignment step
        for (int i = 0; i < N; ++i)
        {
            float bestDist = numeric_limits<float>::max();
            int best = 0;
            for (int j = 0; j < K; ++j)
            {
                float dist = 0.0f;
                for (int d = 0; d < D; ++d)
                {
                    float diff = points[i * D + d] - centroids[j * D + d];
                    dist += diff * diff;
                }
                if (dist < bestDist)
                {
                    bestDist = dist;
                    best = j;
                }
            }
            if (labels[i] != best)
                changed = true;
            labels[i] = best;
        }
        // Update centroids
        fill(newCentroids.begin(), newCentroids.end(), 0.0f);
        fill(counts.begin(), counts.end(), 0);
        for (int i = 0; i < N; ++i)
        {
            int c = labels[i];
            counts[c]++;
            for (int d = 0; d < D; ++d)
            {
                newCentroids[c * D + d] += points[i * D + d];
            }
        }
        for (int j = 0; j < K; ++j)
        {
            if (counts[j] > 0)
            {
                for (int d = 0; d < D; ++d)
                {
                    centroids[j * D + d] = newCentroids[j * D + d] / counts[j];
                }
            }
        }
        if (!changed)
            break; // converged
    }
    auto t2 = chrono::high_resolution_clock::now();
    double elapsed = chrono::duration_cast<chrono::duration<double>>(t2 - t1).count();
    cout << "CPU time: " << elapsed << " sec" << endl;
    return 0;
}
