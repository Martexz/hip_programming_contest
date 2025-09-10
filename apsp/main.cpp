#include "main.h"

int main(int argc, char* argv[]){
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <input_file>" << std::endl;
        return 1;
    }
    std::ifstream input_file;
    std::string filename = argv[1];

    input_file.open(filename);
    if (!input_file.is_open()) {
        std::cerr << "fileopen error " << filename << std::endl;
        return 1;
    }

    int V, E;
    input_file >> V >> E;
    
    std::vector<std::vector<int>> G(V, std::vector<int>(V, 1073741823));  // 2^30-1
    std::vector<std::vector<int>> output(V, std::vector<int>(V));
    
    for(int i = 0; i < V; i++) {
        G[i][i] = 0;
    }
    
    int u, v, w;
    for (int i = 0; i < E; ++i) {
        input_file >> u >> v >> w;
        G[u][v] = w;
    }
    input_file.close();

    solve(G, output, V, E);
    for (int i = 0; i < V; ++i) {
        for (int j = 0; j < V; ++j)
            std::cout << output[i][j] << " ";
        std::cout << std::endl;
    }
    // std::ofstream out;
    // out.open("res.out");
    // for (int i = 0; i < V; ++i) {
    //     for (int j = 0; j < V; ++j)
    //         out << output[i][j] << " ";
    //     out << std::endl;
    // }
    std::cout << std::endl;
}