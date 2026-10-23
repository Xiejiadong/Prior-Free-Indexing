#include "oodpglib/oodpg_hnsw.h"
#include "tools/data_loader.h"
#include "tools/result_evaluation_rabitq.h"
#include <iostream>
using namespace OODPGlib;

int main(int argc, char *argv[])
{
    std::unordered_map<std::string, std::string> paths;
    int efC, BatchSZ, M;
    bool OOD_flag = 1;
    for (int i = 0; i < argc; i++)
    {
        std::string arg = argv[i];
        if (arg == "--base_data_path")
            paths["base_data_path"] = argv[i + 1];
        if (arg == "--train_query_path")
            paths["train_query_path"] = argv[i + 1];
        if (arg == "--train_gt_path")
            paths["train_gt_path"] = argv[i + 1];
        if (arg == "--base_graph_path")
            paths["base_graph_path"] = argv[i + 1];
        if (arg == "--metric")
            paths["metric"] = argv[i + 1];
        if (arg == "--result_index_path")
            paths["result_index_path"] = argv[i + 1];
        if (arg == "--ef")
            efC = std::stoi(argv[i + 1]);
        if (arg == "--M")
            M = std::stoi(argv[i + 1]);
        if (arg == "--batch_size")
            BatchSZ = std::stoi(argv[i + 1]);
        if (arg == "--ID")
            OOD_flag = 0;
    }

    std::string base_path = paths["base_data_path"];
    std::cout << "base_data_path: " << base_path << "\n";
    std::string train_query_path = paths["train_query_path"];
    std::cout << "train_query_path: " << train_query_path << "\n";
    std::string train_gt_path = paths["train_gt_path"];
    std::cout << "train_gt_path: " << train_gt_path << "\n";
    std::string base_index_path = paths["base_graph_path"];
    std::cout << "base_graph_path: " << base_index_path << "\n";
    std::string result_index_path = paths["result_index_path"];
    std::cout << "result_index_path: " << result_index_path << "\n";
    std::string metric_str = paths["metric"];

    size_t train_number = 0;
    size_t train_gt_dim = 0, vecdim = 0;

    Metric metric;
    if (metric_str == "ip_rabitq")
    {
        std::cout << "metric ip\n";
        metric = IP_RaBitQ;
    }
    else if (metric_str == "l2_rabitq")
    {
        std::cout << "metric l2\n";
        metric = L2_RaBitQ;
    }
    else
    {
        throw std::runtime_error("Error: Unsupported metric type.");
    }

    auto hnsw_OODPG_rabitq = new HNSW_OODPG_RaBitQ(metric, base_index_path, OOD_flag);

    std::cout << "ID HNSW Information:\n";
    hnsw_OODPG_rabitq->hnsw_OODPG->printGraphInfo();
    std::cout << "\n";

    auto train_query_in = getVectorsHead(train_query_path, train_number, vecdim);
    auto train_gt_in = getVectorsHead(train_gt_path, train_number, train_gt_dim); // train_gt_dim >= S
    int efw = efC;
    efC = (int)train_number;
    double avg_recall = 0;
    int batch_size = std::max(BatchSZ, (int)log(train_number)), batchId = 0;

    std::cout << "batch_size: " << batch_size << "\n";

    double diff = 0, last_diff = 0;
    int lastid = 0;
    for (int starti = 0; starti < train_number; starti += batch_size)
    {
        batchId++;
        double *recall = new double[batch_size];
        std::vector<float *> train_query;
        std::vector<int *> train_gt;
        for (int i = starti; i < std::min((int)train_number, starti + batch_size); i++)
        {
            auto query = getNextVector<float>(train_query_in, vecdim);
            auto gt = getNextVector<int>(train_gt_in, train_gt_dim);
            train_query.push_back(query);
            train_gt.push_back(gt);
        }
        auto start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic) num_threads(32)
        for (int i = starti; i < std::min((int)train_number, starti + batch_size); i++)
        {
            int k = 100;

            std::vector<std::pair<float, id_t>> IDk;
            std::vector<std::pair<float, id_t>> search_gt;
            hnsw_OODPG_rabitq->SearchGraph(train_query[i - starti], k, efC / batchId, efw, IDk, search_gt, false);

            int *result = new int[500];
            hnsw_OODPG_rabitq->FixGraph(search_gt, result, IDk, k, M, false);

            std::unordered_set<id_t> gtset;
            for (int j = 0; j < 10; ++j)
            {
                gtset.insert(train_gt[i - starti][j]);
            }
            int acc = 0;
            for (int j = 0; j < k; ++j)
            {
                if (gtset.find(result[j]) != gtset.end())
                {
                    ++acc;
                    gtset.erase(result[j]);
                }
            }
            recall[i - starti] = (float)acc / 10;
            IDk.clear();
            search_gt.clear();
            delete[] result;
        }
        auto end = std::chrono::high_resolution_clock::now();
        diff += std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        double current_recall = 0;
        for (int i = starti; i < std::min((int)train_number, starti + batch_size); i++)
            avg_recall += recall[i - starti],
                current_recall += recall[i - starti];
        delete[] recall;
        train_query.clear();
        train_gt.clear();
        if (batchId <= 20 || batchId % 100 == 0)
            std::cout << "Finished " << batchId * batch_size
                      << " queries\tRecall: " << avg_recall / batchId / batch_size
                      << "\tElapsed time: " << diff / 1000.0 << " s"
                      << "\tQPS: " << batch_size * (batchId - lastid) / ((diff - last_diff) / 1000.0)
                      << std::endl,
                lastid = batchId, last_diff = diff;
    }

    std::cout << "OODPG latency: " << diff << " ms.\n\n";

    std::cout << "HNSW_OODPG Information:\n";
    hnsw_OODPG_rabitq->hnsw_OODPG->printGraphInfo();
    std::cout << "\n";

    hnsw_OODPG_rabitq->StoreIndex(result_index_path);
    return 0;
}