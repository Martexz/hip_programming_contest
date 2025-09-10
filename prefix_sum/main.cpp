#include "main.h"

int main(int argc, char* argv[]) {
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

    int N;
    input_file >> N;

    std::vector<int> input(N), output(N);
    for(int i = 0; i < N; ++i) 
        input_file >> input[i];
    input_file.close();

    std::vector<int> cpu_output(N);
    
    solve(input.data(), output.data(), N);
    // 输出结果到文件
    for(int i = 0; i < N; ++i) 
        std::cout << output[i] << " ";
    std::cout << std::endl;

    // std::ofstream output_file;
    // output_file.open("res.out");
    // for(int i = 0; i < N; ++i) 
    //     output_file << output[i] << " ";
    // output_file << std::endl;
    // output_file.close();
    
    // // 输出性能对比信息
    // std::cout << "数组大小: " << N << std::endl;
    // std::cout << "GPU执行时间: " << std::fixed << std::setprecision(3) 
    //           << gpu_duration.count() / 1000.0 << " ms" << std::endl;
    // std::cout << "CPU执行时间: " << std::fixed << std::setprecision(3) 
    //           << cpu_duration.count() / 1000.0 << " ms" << std::endl;
    // std::cout << "加速比: " << std::fixed << std::setprecision(2)
    //           << static_cast<float>(cpu_duration.count()) / gpu_duration.count() << "x" << std::endl;
    // std::cout << "结果验证: " << (results_match ? "通过" : "失败") << std::endl;
}
