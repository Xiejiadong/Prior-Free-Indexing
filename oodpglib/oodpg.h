#pragma once

#include <memory>
#include <atomic>
#include <shared_mutex>
#include <bitset>
#include <unordered_set>
#include <boost/functional/hash.hpp>
#include <map>
#include <type_traits>
#include "node.h"
#include "utils/search_list.h"
#include "utils/visited_list.h"
#include "metric/l2.h"
#include "metric/ip.h"
#include "metric/rabitq.h"
#include "rabitqlib/quantization/rabitq.hpp"

static const size_t MAX_Nq = 200;
static const size_t MAX_S = 200;

namespace OODPGlib
{

    enum Metric
    {
        L2_float = 1,
        IP_float = 2,
        L2_uint8 = 3,
        IP_uint8 = 4,
        L2_RaBitQ = 5,
        IP_RaBitQ = 6,
        L2_RaBitQ_b8_q8 = 7,
        IP_RaBitQ_b8_q8 = 8,
        IP_RaBitQ_b8_q32 = 9,
    };

    template <typename T>
    class HNSW_OODPG
    {
    private:
        // lock when updating neighbors
        std::vector<std::shared_mutex> node_locks;
        size_t M0 = 0; // out-degree of base layer
        size_t M = 0;  // used for insertion
        size_t MEX = 0;
        Metric metric_type;

    public:
        std::vector<node> Graph;
        std::vector<node> OODGraph;
        size_t Degree;
        char *vecdata;
        Space<T> *space;
        Space<T> *query_space; // used when q_bits != b_bits
        size_t dim;
        size_t entry_point = 0;
        size_t max_elements;
        std::atomic<size_t> n = 0;
        std::shared_ptr<VisitedListPool> visited_list_pool_{nullptr};

        std::shared_mutex delete_lock;
        std::unordered_set<id_t> delete_ids;

        size_t size_per_element = 0;

        HNSW_OODPG(Metric metric, size_t dimension, size_t max_elements, size_t M_ = 16, size_t MEX_ = 48)
            : node_locks(max_elements), M(M_), MEX(MEX_), metric_type(metric)
        {
            M0 = 2 * M;
            this->dim = dimension;
            this->max_elements = max_elements;
            this->size_per_element = dim * sizeof(T) + 1; // 8 bits for delete flag

            if constexpr (std::is_same_v<T, float>)
            {
                if (metric == L2_float)
                {
                    space = new L2Space_float(dim);
                    query_space = new L2Space_float(dim);
                }
                else if (metric == IP_float)
                {
                    space = new IPSpace_float(dim);
                    query_space = new IPSpace_float(dim);
                }
                else
                {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            }
            else if constexpr (std::is_same_v<T, uint8_t>)
            {
                if (metric == IP_RaBitQ_b8_q8)
                {
                    space = new IPSpace_RaBitQ(dim, 8, 8);
                    query_space = new IPSpace_RaBitQ(dim, 8, 8);
                }
                else if (metric == L2_RaBitQ_b8_q8)
                {
                    space = new L2Space_RaBitQ(dim, 8, 8);
                    query_space = new L2Space_RaBitQ(dim, 8, 8);
                }
                else
                {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            }
            else
            {
                throw std::runtime_error("Error: Unsupported metric type.");
            }

            vecdata = new char[size_per_element * max_elements];
            Graph.resize(this->max_elements);
            visited_list_pool_ = std::shared_ptr<VisitedListPool>(new VisitedListPool(1, this->max_elements));
        }

        HNSW_OODPG(Metric metric, std::string path, bool OOD_flag)
            : metric_type(metric)
        {
            std::ifstream input(path, std::ios::binary);

            input.read((char *)&M, sizeof(M));
            Degree = M;
            input.read((char *)&M0, sizeof(M0));
            input.read((char *)&MEX, sizeof(MEX));
            input.read((char *)&n, sizeof(n));
            input.read((char *)&entry_point, sizeof(entry_point));
            input.read((char *)&dim, sizeof(dim));
            input.read((char *)&max_elements, sizeof(max_elements));
            this->size_per_element = dim * sizeof(T) + 1; // 8 bits for delete flag
            if constexpr (std::is_same_v<T, float>)
            {
                if (metric == L2_float)
                {
                    space = new L2Space_float(dim);
                    query_space = new L2Space_float(dim);
                }
                else if (metric == IP_float)
                {
                    space = new IPSpace_float(dim);
                    query_space = new IPSpace_float(dim);
                }
                else
                {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            }
            else if constexpr (std::is_same_v<T, uint8_t>)
            {
                if (metric == IP_RaBitQ_b8_q8)
                {
                    space = new IPSpace_RaBitQ(dim, 8, 8);
                    query_space = new IPSpace_RaBitQ(dim, 8, 8);
                }
                else if (metric == L2_RaBitQ_b8_q8)
                {
                    space = new L2Space_RaBitQ(dim, 8, 8);
                    query_space = new L2Space_RaBitQ(dim, 8, 8);
                }
                else
                {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            }
            else
            {
                throw std::runtime_error("Error: Unsupported metric type.");
            }

            vecdata = new char[size_per_element * max_elements];
            input.read(vecdata, max_elements * size_per_element);

            std::vector<std::shared_mutex>(this->max_elements).swap(node_locks);
            Graph.resize(this->max_elements);
            OODGraph.resize(this->max_elements);
            visited_list_pool_ = std::shared_ptr<VisitedListPool>(new VisitedListPool(1, this->max_elements));

            for (int i = 0; i < n; ++i)
            {
                Graph[i].LoadIndex(input);
            }

            if (OOD_flag)
            {
                for (int i = 0; i < n; ++i)
                {
                    OODGraph[i].LoadIndex(input);
                }
            }
        }

        ~HNSW_OODPG()
        {
            delete[] vecdata;
            delete space;
            delete query_space;
        }

        void set_new_metric(Metric metric)
        {
            delete space;
            delete query_space;
            if constexpr (std::is_same_v<T, float>)
            {
                if (metric == L2_float)
                {
                    space = new L2Space_float(dim);
                    query_space = new L2Space_float(dim);
                }
                else if (metric == IP_float)
                {
                    space = new IPSpace_float(dim);
                    query_space = new IPSpace_float(dim);
                }
                else
                {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            }
            else if constexpr (std::is_same_v<T, uint8_t>)
            {
                if (metric == IP_RaBitQ_b8_q8)
                {
                    space = new IPSpace_RaBitQ(dim, 8, 8);
                    query_space = new IPSpace_RaBitQ(dim, 8, 8);
                }
                else if (metric == IP_RaBitQ_b8_q32)
                {
                    space = new IPSpace_RaBitQ(dim, 8, 8);
                    query_space = new IPSpace_RaBitQ(dim, 8, 32); // only using 32 bits for querying and fixing
                }
                else if (metric == L2_RaBitQ_b8_q8)
                {
                    space = new L2Space_RaBitQ(dim, 8, 8);
                    query_space = new L2Space_RaBitQ(dim, 8, 8);
                }
                else
                {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            }
            else
            {
                throw std::runtime_error("Error: Unsupported metric type.");
            }
        }

        void resize(size_t new_max_elements)
        {
            if (new_max_elements <= this->max_elements)
            {
                return;
            }

            auto new_vecdata = new char[size_per_element * new_max_elements];
            memcpy(new_vecdata, vecdata, size_per_element * max_elements);
            delete[] vecdata;
            vecdata = new_vecdata;

            this->max_elements = new_max_elements;
            std::vector<std::shared_mutex>(new_max_elements).swap(node_locks);
            Graph.resize(new_max_elements);
            visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));
        }

        void StoreIndex(std::string path)
        {
            std::ofstream output(path, std::ios::binary);

            output.write((char *)&M, sizeof(M));
            output.write((char *)&M0, sizeof(M0));
            output.write((char *)&MEX, sizeof(MEX));
            output.write((char *)&n, sizeof(n));
            output.write((char *)&entry_point, sizeof(entry_point));
            output.write((char *)&dim, sizeof(dim));
            output.write((char *)&max_elements, sizeof(max_elements));
            output.write(vecdata, max_elements * size_per_element);
            for (int i = 0; i < n; ++i)
            {
                Graph[i].StoreIndex(output);
            }
            // std::cout << OODGraph.size() << std::endl;
            if (OODGraph.size() == n)
            {
                for (int i = 0; i < n; ++i)
                {
                    OODGraph[i].StoreIndex(output);
                }
            }
        }

        T *getData(id_t u)
        {
            return (T *)(vecdata + u * size_per_element + 1);
        }

        void SetData(id_t u, T *data)
        {
            memcpy(getData(u), data, sizeof(T) * dim);
        }

        // <neighbors, out-degree>
        auto getNeighbors(id_t u)
        {
            auto tmp = Graph[u].get_neighbors();
            return std::tuple{tmp, GET_SZ((uint8_t *)tmp), GET_OODPG_CAPACITY((uint8_t *)tmp) - GET_OODPG_SZ((uint8_t *)tmp) + 1};
        }

        auto getOODNeighbors(id_t u)
        {
            auto tmp = OODGraph[u].get_neighbors();
            return std::tuple{tmp, GET_SZ((uint8_t *)tmp), GET_OODPG_CAPACITY((uint8_t *)tmp) - GET_OODPG_SZ((uint8_t *)tmp) + 1};
        }

        auto getBaseGraphNeighbors(id_t u)
        {
            auto tmp = Graph[u].get_neighbors();
            return std::tuple{tmp, GET_SZ((uint8_t *)tmp) - GET_OODPG_SZ((uint8_t *)tmp), GET_OODPG_CAPACITY((uint8_t *)tmp) + 1};
        }

        float getDist(id_t u, id_t v)
        {
            return space->dist_func(getData(u), getData(v));
        }

        float getDist(id_t u, T *data)
        {
            return space->dist_func(getData(u), data);
        }

        float getQueryDist(id_t u, T *query_data)
        {
            return query_space->dist_func(getData(u), query_data);
        }

        std::vector<std::pair<float, id_t>>
        getNeighborsByHeuristic(std::vector<std::pair<float, id_t>> &neighbor_candidates, const size_t M)
        {
            if (neighbor_candidates.size() <= M)
            {
                return neighbor_candidates;
            }

            std::vector<std::pair<float, id_t>> return_list;

            for (auto [dist_to_query, cur_id] : neighbor_candidates)
            {
                if (return_list.size() >= M)
                {
                    break;
                }
                bool good = true;

                for (auto [_, exist_id] : return_list)
                {
                    float curdist = getDist(exist_id, cur_id);
                    if (curdist < dist_to_query)
                    {
                        good = false;
                        break;
                    }
                }
                if (good)
                {
                    return_list.push_back({dist_to_query, cur_id});
                }
            }

            return return_list;
        }

        void HNSWBottomLayerInsertion(T *data, id_t cur_id, size_t efC)
        {
            size_t NDC = 0;
            auto res = searchKnnBaseGraphConstruction(data, efC, efC, NDC);
            auto neighbors = getNeighborsByHeuristic(res, M);

            { // add edge (cur_id, neighbor_id)
                std::unique_lock<std::shared_mutex> lock(node_locks[cur_id]);
                Graph[cur_id].replace_base_graph_neighbors(neighbors);
            }

            // add edge (neighbor_id, cur_id)
            for (auto [_, neighbor_id] : neighbors)
            {
                std::unique_lock<std::shared_mutex> lock(node_locks[neighbor_id]);
                auto [ids, sz, st] = getBaseGraphNeighbors(neighbor_id);
                if (sz < M0)
                {
                    Graph[neighbor_id].add_base_graph_neighbors(cur_id);
                }
                else
                {
                    // finding the "weakest" element to replace it with the new one
                    float d_max = getDist(neighbor_id, cur_id);
                    // Heuristic:
                    std::vector<std::pair<float, id_t>> candidates;
                    candidates.push_back({d_max, cur_id});
                    for (int j = st; j < st + sz; j++)
                    {
                        candidates.push_back({getDist(ids[j], neighbor_id), ids[j]});
                    }
                    std::sort(candidates.begin(), candidates.end());
                    auto neighbors = getNeighborsByHeuristic(candidates, M0);

                    Graph[neighbor_id].replace_base_graph_neighbors(neighbors);
                }
            }
        }

        // The insertion method is HNSW's bottom layer
        void InsertPoint(id_t id, size_t efC, T *vec)
        {
            if (id >= max_elements)
            {
                throw std::runtime_error("Error: id > max_elements.");
            }
            SetData(id, vec);
            auto data = getData(id);

            if (n != 0)
            {
                HNSWBottomLayerInsertion(data, id, efC);
            }
            ++n;
            if (n % 100000 == 0)
            {
                SetEntryPoint();
            }
        }

        // remove r% OODPG edges
        void PartialRemoveEdges(float r)
        {
            for (int i = 0; i < n; ++i)
            {
                std::unique_lock<std::shared_mutex> lock(node_locks[i]);
                auto neighbors = Graph[i].neighbors;
                std::vector<id_t> new_neighbors;
                uint8_t OODPG_sz = GET_OODPG_SZ((uint8_t *)neighbors);
                uint8_t OODPG_capacity = GET_OODPG_CAPACITY((uint8_t *)neighbors);
                if (OODPG_sz == 0)
                {
                    continue;
                }
                else
                {
                    int st = OODPG_capacity - OODPG_sz;
                    for (int j = st; j < std::max(1, (int32_t)(OODPG_sz * (1.0 - r))) + st; ++j)
                    {
                        new_neighbors.push_back(neighbors[j + 1]);
                    }
                }
                Graph[i].replace_OODPG_neighbors(new_neighbors);
            }
        }

        void set_deleted(id_t id)
        {
            (vecdata + id * size_per_element)[0] = true;
        }
        bool is_deleted(id_t id)
        {
            return (vecdata + id * size_per_element)[0];
        }

        // You can replace the data corresponding to the deleted ID with a new vector and re-insert it after calling DeleteAllFlagNodesByOODPG.
        void DeleteAllFlagPointsByOODPG(size_t efC_delete = 500, size_t Threads = 32)
        {
            std::unordered_set<id_t> ids;
            {
                std::unique_lock<std::shared_mutex> lock(delete_lock);
                ids = delete_ids;
                delete_ids.clear();
            }

// delete correspoding edges
#pragma omp parallel for schedule(dynamic) num_threads(Threads)
            for (int i = 0; i < n; ++i)
            {
                if (ids.find(i) != ids.end())
                {
                    Graph[i].delete_node();
                }
                else
                {
                    // replace OODPG neighbors and base graph neighbors
                    auto [outs, sz, st] = getNeighbors(i);
                    uint8_t OODPG_sz = GET_OODPG_SZ((uint8_t *)outs);
                    uint8_t OODPG_capacity = GET_OODPG_CAPACITY((uint8_t *)outs);
                    uint8_t base_sz = sz - OODPG_sz;

                    std::vector<id_t> new_neighbors;
                    for (int j = OODPG_capacity - OODPG_sz; j < OODPG_capacity; ++j)
                    {
                        if (ids.find(outs[j + 1]) == ids.end())
                        { // not deleted
                            new_neighbors.push_back(outs[j + 1]);
                        }
                    }

                    std::vector<std::pair<float, id_t>> new_neighbors2;
                    for (int j = OODPG_capacity; j < OODPG_capacity + base_sz; ++j)
                    {
                        if (ids.find(outs[j + 1]) == ids.end())
                        { // not deleted
                            new_neighbors2.push_back({0, outs[j + 1]});
                        }
                    }

                    Graph[i].replace_OODPG_neighbors(new_neighbors);
                    Graph[i].replace_base_graph_neighbors(new_neighbors2);
                }
            }

            std::vector<id_t> v_ids;
            for (auto u : ids)
            {
                v_ids.push_back(u);
            }

#pragma omp parallel for schedule(dynamic) num_threads(Threads)
            for (int i = 0; i < v_ids.size(); ++i)
            {
                if (i % 100000 == 0)
                {
                    std::cout << "delete number " << i << "\n";
                }
                int *gt = new int[500];
                AKNNGroundTruth(getData(v_ids[i]), gt, 500, efC_delete);
                OODPG(getData(v_ids[i]), gt, 100, 100);
                delete[] gt;
            }
        }

        // This function is not thread-safe.
        // We only guarantee it can be called concurrently with DeleteAllFlagPointsByOODPG.
        void DeletePointByFlag(id_t id)
        {
            set_deleted(id);
            {
                std::shared_lock<std::shared_mutex> lock(delete_lock);
                if (id != entry_point)
                {
                    delete_ids.insert(id);
                    n = n - 1;
                }
            }
        }

        std::unordered_map<id_t, std::vector<id_t>> ComputeGq(int *gt, size_t S)
        {
            std::unordered_map<id_t, std::vector<id_t>> G;
            std::unordered_set<id_t> Vq;
            for (int i = 0; i < S; ++i)
            {
                Vq.insert(gt[i]);
            }
            for (int i = 0; i < S; ++i)
            {
                int u = gt[i];
                auto [ids, sz, st] = getNeighbors(u);
                for (int j = st; j < st + sz; ++j)
                {
                    id_t v = ids[j];
                    if (Vq.find(v) == Vq.end())
                    {
                        continue;
                    }
                    G[u].push_back(v);
                }
            }

            return G;
        }

        std::vector<std::vector<uint16_t>> CalculateHardness(int *gt, size_t Nq, size_t Kh, size_t S)
        {
            auto Gq = ComputeGq(gt, S);
            std::unordered_map<id_t, uint16_t> p2rank;
            for (int i = 0; i < S; ++i)
            {
                p2rank[gt[i]] = i;
            }

            std::vector<std::vector<uint16_t>> H;
            std::bitset<MAX_S> f[S];
            H.resize(Nq);
            for (int i = 0; i < Nq; ++i)
            {
                H[i].resize(Nq, EH_INF);
            }
            for (int h = 0; h < S; ++h)
            {
                f[h][h] = 1;
                if (h < Nq)
                {
                    H[h][h] = h;
                }
            }

            for (auto [u, neighbors] : Gq)
            {
                int i = p2rank[u];
                for (auto v : neighbors)
                {
                    int j = p2rank[v];
                    f[i][j] = 1;
                    if (i < Nq && j < Nq)
                    {
                        H[i][j] = std::max(i, j);
                    }
                }
            }

            for (int h = 0; h < S; ++h)
            {
                for (int i = 0; i < S; ++i)
                {
                    /*
                        for(int j = 0; j < S; ++j) {
                            f[i][j] = f[i][h] | f[h][j]
                        }
                    */
                    auto last = f[i];
                    if (f[i][h])
                    {
                        f[i] |= f[h];
                    }
                    last ^= f[i];
                    if (i < Nq && last.count() > 0)
                    {
                        for (int j = 0; j < Nq; ++j)
                        {
                            if (last[j] == 1)
                            {
                                H[i][j] = std::max(std::max(i, j), h);
                            }
                        }
                    }
                }
            }
            return H;
        }

        auto getDefectsFixingEdges(
            std::bitset<MAX_Nq> f[],
            std::vector<std::vector<uint16_t>> &H,
            T *query, int *gt, size_t Nq, size_t Kh)
        {

            std::unordered_map<id_t, std::vector<std::pair<id_t, uint16_t>>> new_edges;

            std::vector<std::pair<float, std::pair<int, int>>> vs;
            for (int i = 0; i < Nq; ++i)
            {
                for (int j = 0; j < Nq; ++j)
                {
                    if (f[i][j] == 1)
                    {
                        continue;
                    }
                    int u = gt[i];
                    int v = gt[j];
                    float d = getDist(u, v);
                    vs.push_back({d, {i, j}});
                }
            }
            std::sort(vs.begin(), vs.end());

            for (auto [d, e] : vs)
            {
                int s = e.first;
                int t = e.second;
                if (f[s][t] == 1)
                {
                    continue;
                }

                int u = gt[s];
                int v = gt[t];

                new_edges[u].push_back({v, H[s][t]});

                f[s][t] = 1;
                for (int i = 0; i < Nq; ++i)
                {
                    if (f[i][s])
                    {
                        f[i] |= f[t];
                    }
                }
            }
            return new_edges;
        }

        void OODPG(T *query, int *gt, size_t Nq = 100, size_t Kh = 100)
        {
            if (Nq > MAX_Nq)
            {
                throw std::runtime_error("Error: Nq >= MAX_Nq.");
            }
            auto H = CalculateHardness(gt, Nq, Kh, std::min(MAX_S, 2 * Nq));
            std::bitset<MAX_Nq> f[Nq];
            for (int i = 0; i < Nq; ++i)
            {
                for (int j = 0; j < Nq; ++j)
                {
                    f[i][j] = (H[i][j] <= Kh) ? 1 : 0;
                }
            }
            auto new_edges = getDefectsFixingEdges(f, H, query, gt, Nq, Kh);
            for (auto [u, vs] : new_edges)
            {
                std::unique_lock<std::shared_mutex> lock(node_locks[u]);
                for (auto [v, eh] : vs)
                {
                    // printf("add edges %d %d\n", u,v);
                    Graph[u].add_OODPG_neighbors(v, eh, MEX);
                }
            }
        }

        // return S = {v | delta(v, q) < delta(u, q)}
        std::vector<id_t> searchCloserPoints(T *query_data, size_t ef, size_t u, size_t &ndc)
        {
            // Search_PriorityQueue q0(ef, visited_list_pool_);
            // Search_Array q0(ef, visited_list_pool_);
            Search_QuadHeap q0(ef, visited_list_pool_);
            auto q = &q0;

            std::vector<id_t> res;
            float dist_u_q = getQueryDist(u, query_data);
            q->push(u, dist_u_q, is_deleted(u));
            q->set_visited(u);
            while (!q->is_empty())
            {
                std::pair<float, id_t> current_node_pair = q->get_next_id();
                id_t current_node_id = current_node_pair.second;

                float candidate_dist = -current_node_pair.first;
                bool flag_stop_search;
                flag_stop_search = candidate_dist > q->get_dist_bound();

                if (flag_stop_search)
                {
                    break;
                }

                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getNeighbors(current_node_id);
                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        if (dist < dist_u_q && !is_deleted(candidate_id))
                        {
                            res.push_back(candidate_id);
                        }
                        q->push(candidate_id, dist, is_deleted(candidate_id));
                        ndc += 1;
                    }
                }
            }
            q->releaseVisitedList();
            return res;
        }

        /* Experiments show that for most historical queries,
           a single round of RF is sufficient to bring the search to the vicinity of the query.
           For simplicity, we perform only one round of RFix.
        */
        void RFix(T *query, int *gt, size_t Nq = 10, size_t efC = 1500)
        {
            size_t ndc = 0;
            size_t k = 1;
            auto result = searchKnn(query, k, Nq, ndc);

            id_t ANN = result[0].second;
            float d1 = result[0].first;
            float d2 = getQueryDist(gt[Nq - 1], query);
            if (d1 > d2)
            { // can not reach NG_{Nq,q}
                auto res = searchCloserPoints(query, efC, ANN, ndc);

                id_t u = ANN;
                std::vector<std::pair<float, id_t>> candidates;
                for (auto i : res)
                {
                    candidates.push_back({getDist(u, i), i});
                }
                std::sort(candidates.begin(), candidates.end());

                auto neighbors = getNeighborsByHeuristic(candidates, 6);

                {
                    std::unique_lock<std::shared_mutex> lock(node_locks[u]);
                    for (auto [d, v] : neighbors)
                    {
                        Graph[u].add_OODPG_neighbors(v, MAX_S + 1, MEX);
                    }
                }
            }
        }

        void AKNNGroundTruth(T *query, int *gt, size_t k, size_t efC)
        {
            size_t ndc = 0;
            auto result = searchKnn(query, k, efC, ndc);
            for (int i = 0; i < k; ++i)
            {
                gt[i] = result[i].second;
            }
        }

        // set ep to centroid
        // TODO(): now ep is always 0 when using rabitq
        void SetEntryPoint()
        {
            T *centroid = new T[dim];
            memset(centroid, 0, sizeof(T) * dim);
            for (int i = 0; i < n; ++i)
            {
                if (is_deleted(i))
                {
                    continue;
                }
                auto data = getData(i);
                for (int d = 0; d < dim; ++d)
                {
                    centroid[d] += data[d];
                }
            }

            for (int d = 0; d < dim; ++d)
            {
                centroid[d] /= n;
            }

            id_t ep = 0;
            float min_dis = std::numeric_limits<float>::max();
            for (int i = 0; i < n; ++i)
            {
                auto dis = space->dist_func(centroid, getData(i));
                if (dis < min_dis)
                {
                    min_dis = dis;
                    ep = i;
                }
            }
            entry_point = ep;
            delete[] centroid;
        }

        // only used for construction (query_data.bits == base_data.bits)
        std::vector<std::pair<float, id_t>> searchKnnBaseGraphConstruction(T *query_data, size_t k, size_t ef, size_t &ndc)
        {
            if (ef < k)
            {
                throw std::runtime_error("Error: efs < k.");
            }
            // Search_PriorityQueue q0(ef, visited_list_pool_);
            // Search_Array q0(ef, visited_list_pool_);
            Search_QuadHeap q0(ef, visited_list_pool_);
            auto q = &q0;

            float dist = getDist(entry_point, query_data);
            q->push(entry_point, dist, is_deleted(entry_point));
            q->set_visited(entry_point);
            while (!q->is_empty())
            {
                std::pair<float, id_t> current_node_pair = q->get_next_id();
                id_t current_node_id = current_node_pair.second;

                float candidate_dist = -current_node_pair.first;
                bool flag_stop_search;
                flag_stop_search = candidate_dist > q->get_dist_bound();

                if (flag_stop_search)
                {
                    break;
                }

                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getBaseGraphNeighbors(current_node_id);

                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }

                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));

                        ndc += 1;
                    }
                }
            }
            q->releaseVisitedList();
            auto res = q->get_result(k);

            return res;
        }

        std::vector<std::pair<float, id_t>> searchKnnEF(T *query_data, size_t k, size_t ef, size_t &ndc)
        {
            size_t hop_limit = std::numeric_limits<int>::max();
            size_t hop = 0;
            if (ef < k)
            {
                hop_limit = ef;
                ef = k;
            }

            // Search_PriorityQueue q0(ef, visited_list_pool_);
            // Search_Array q0(ef, visited_list_pool_);
            Search_QuadHeap q0(ef, visited_list_pool_);
            auto q = &q0;

            float dist = getQueryDist(entry_point, query_data);
            q->push(entry_point, dist, is_deleted(entry_point));
            q->set_visited(entry_point);
            while (!q->is_empty())
            {
                if (hop > hop_limit)
                {
                    break;
                }
                std::pair<float, id_t> current_node_pair = q->get_next_id();
                id_t current_node_id = current_node_pair.second;

                float candidate_dist = -current_node_pair.first;
                bool flag_stop_search;
                flag_stop_search = candidate_dist > q->get_dist_bound();

                if (flag_stop_search)
                {
                    break;
                }
                hop += 1;
                // std::cout<<current_node_id<<" "<<candidate_dist<<"\n";
                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getNeighbors(current_node_id);
                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));

                        ndc += 1;
                    }
                }
            }
            q->releaseVisitedList();
            auto res = q->get_result(k);
            return res;
        }

        std::vector<std::pair<float, id_t>> FixsearchKnn(T *query_data, size_t k, size_t ef, size_t &ndc)
        {
            size_t hop_limit = std::numeric_limits<int>::max();
            size_t hop = 0;
            if (ef < k)
            {
                hop_limit = ef;
                ef = k;
            }

            // Search_PriorityQueue q0(ef, visited_list_pool_);
            // Search_Array q0(ef, visited_list_pool_);
            Search_QuadHeap q0(ef, visited_list_pool_);
            auto q = &q0;

            float dist = getQueryDist(entry_point, query_data);
            q->push(entry_point, dist, is_deleted(entry_point));
            q->set_visited(entry_point);
            while (!q->is_empty())
            {
                if (hop > hop_limit)
                {
                    break;
                }
                std::pair<float, id_t> current_node_pair = q->get_next_id();
                id_t current_node_id = current_node_pair.second;

                float candidate_dist = -current_node_pair.first;
                bool flag_stop_search;
                flag_stop_search = candidate_dist > q->get_dist_bound();

                if (flag_stop_search)
                {
                    break;
                }
                hop += 1;
                // std::cout<<current_node_id<<" "<<candidate_dist<<"\n";
                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getNeighbors(current_node_id);
                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));

                        ndc += 1;
                    }
                }
            }
            q->releaseVisitedList();
            auto res = q->get_result(k);
            return res;
        }

        std::vector<id_t> extractNodeBaseNeighbors(node &nd)
        {
            auto outs = nd.get_neighbors();
            uint8_t sz = GET_SZ((uint8_t *)outs);
            uint8_t st = GET_OODPG_CAPACITY((uint8_t *)outs) + 1;
            std::vector<id_t> res;
            res.reserve(sz);
            for (int i = 0; i < sz; ++i)
            {
                res.push_back(outs[st + i]);
            }
            return res;
        }

        std::vector<id_t> uniqueKeepOrder(const std::vector<id_t> &ids)
        {
            std::vector<id_t> res;
            res.reserve(ids.size());
            std::unordered_set<id_t> seen;
            for (auto id : ids)
            {
                if (seen.insert(id).second)
                {
                    res.push_back(id);
                }
            }
            return res;
        }

        std::vector<id_t> pruneByHeuristicIds(id_t src, const std::vector<id_t> &ids, size_t limit)
        {
            auto uniq = uniqueKeepOrder(ids);
            if (uniq.size() <= limit)
            {
                return uniq;
            }
            std::vector<std::pair<float, id_t>> candidates;
            candidates.reserve(uniq.size());
            for (auto v : uniq)
            {
                candidates.push_back({getDist(src, v), v});
            }
            std::sort(candidates.begin(), candidates.end());
            auto keep = getNeighborsByHeuristic(candidates, limit);
            std::vector<id_t> res;
            res.reserve(keep.size());
            for (auto &[_, v] : keep)
            {
                res.push_back(v);
            }
            return res;
        }

        std::vector<id_t> buildActiveBaseNeighbors(id_t src,
                                                   const std::vector<id_t> &base_all_raw,
                                                   const std::vector<id_t> &overlay_raw,
                                                   const std::unordered_set<id_t> &force_active_raw)
        {
            auto base_all = uniqueKeepOrder(base_all_raw);
            auto overlay = uniqueKeepOrder(overlay_raw);
            std::unordered_set<id_t> base_set(base_all.begin(), base_all.end());
            std::unordered_set<id_t> force_active;
            for (auto v : force_active_raw)
            {
                if (base_set.find(v) != base_set.end())
                {
                    force_active.insert(v);
                }
            }

            size_t keep_base = 0;
            if (base_all.size() >= overlay.size())
            {
                keep_base = base_all.size() - overlay.size();
            }
            if (keep_base == 0)
            {
                return {};
            }

            std::vector<std::pair<float, id_t>> forced_sorted;
            forced_sorted.reserve(force_active.size());
            for (auto v : force_active)
            {
                forced_sorted.push_back({getDist(src, v), v});
            }
            std::sort(forced_sorted.begin(), forced_sorted.end());

            std::vector<std::pair<float, id_t>> base_candidates;
            base_candidates.reserve(base_all.size());
            for (auto v : base_all)
            {
                if (force_active.find(v) == force_active.end())
                {
                    base_candidates.push_back({getDist(src, v), v});
                }
            }
            std::sort(base_candidates.begin(), base_candidates.end());

            std::vector<std::pair<float, id_t>> selected;
            selected.reserve(base_all.size());
            for (auto v : overlay)
            {
                selected.push_back({getDist(src, v), v});
            }

            std::vector<id_t> active_base;
            active_base.reserve(keep_base);
            std::unordered_set<id_t> active_set;
            for (auto &[dist_to_query, v] : forced_sorted)
            {
                if (active_base.size() >= keep_base)
                {
                    break;
                }
                active_base.push_back(v);
                active_set.insert(v);
                selected.push_back({dist_to_query, v});
            }

            for (auto &[dist_to_query, cur_id] : base_candidates)
            {
                if (active_base.size() >= keep_base)
                {
                    break;
                }
                bool good = true;
                for (auto &[_, exist_id] : selected)
                {
                    float curdist = getDist(exist_id, cur_id);
                    if (curdist < dist_to_query)
                    {
                        good = false;
                        break;
                    }
                }
                if (good)
                {
                    active_base.push_back(cur_id);
                    active_set.insert(cur_id);
                    selected.push_back({dist_to_query, cur_id});
                }
            }

            for (auto &[_, cur_id] : base_candidates)
            {
                if (active_base.size() >= keep_base)
                {
                    break;
                }
                if (active_set.insert(cur_id).second)
                {
                    active_base.push_back(cur_id);
                }
            }
            return active_base;
        }

        void rebuildNodeViews(id_t u,
                              const std::vector<id_t> &base_all_raw,
                              const std::vector<id_t> &overlay_raw,
                              const std::unordered_set<id_t> &force_active_raw,
                              size_t overlay_limit)
        {
            auto base_all = uniqueKeepOrder(base_all_raw);
            std::unordered_set<id_t> base_set(base_all.begin(), base_all.end());

            std::vector<id_t> overlay;
            overlay.reserve(overlay_raw.size());
            std::unordered_set<id_t> seen_overlay;
            for (auto v : overlay_raw)
            {
                if (base_set.find(v) == base_set.end() && seen_overlay.insert(v).second)
                {
                    overlay.push_back(v);
                }
            }

            if (overlay_limit > base_all.size())
            {
                overlay_limit = base_all.size();
            }
            overlay = pruneByHeuristicIds(u, overlay, overlay_limit);
            auto active_base = buildActiveBaseNeighbors(u, base_all, overlay, force_active_raw);
            std::unordered_set<id_t> active_set(active_base.begin(), active_base.end());

            std::vector<std::pair<float, id_t>> graph_neighbors;
            graph_neighbors.reserve(base_all.size());
            for (auto v : active_base)
            {
                graph_neighbors.push_back({0.0f, v});
            }
            for (auto v : base_all)
            {
                if (active_set.find(v) == active_set.end())
                {
                    graph_neighbors.push_back({0.0f, v});
                }
            }
            Graph[u].replace_base_graph_neighbors(graph_neighbors);

            std::vector<std::pair<float, id_t>> overlay_neighbors;
            overlay_neighbors.reserve(overlay.size());
            for (auto v : overlay)
            {
                overlay_neighbors.push_back({0.0f, v});
            }
            OODGraph[u].replace_base_graph_neighbors(overlay_neighbors);
        }

        size_t getEnhanceLocalDegree(size_t nq_sz)
        {
            size_t local_M = 1;
            while (local_M * local_M * local_M - local_M * local_M + local_M < nq_sz)
            {
                ++local_M;
            }
            return local_M;
        }

        std::vector<std::pair<id_t, id_t>> enhanceConnectivityHNSW(const std::vector<std::pair<float, id_t>> &ranked_gt,
                                                                   id_t p1_id)
        {
            std::vector<std::pair<id_t, id_t>> edges;
            if (ranked_gt.empty())
            {
                return edges;
            }

            std::vector<id_t> ranked_ids;
            ranked_ids.reserve(ranked_gt.size());
            std::unordered_set<id_t> seen;
            for (auto &[_, v] : ranked_gt)
            {
                if (seen.insert(v).second)
                {
                    ranked_ids.push_back(v);
                }
            }
            if (ranked_ids.empty())
            {
                return edges;
            }

            std::vector<id_t> work_ids;
            work_ids.reserve(ranked_ids.size());
            for (auto v : ranked_ids)
            {
                if (v != p1_id)
                {
                    work_ids.push_back(v);
                }
            }
            if (work_ids.empty())
            {
                return edges;
            }

            const size_t local_M = getEnhanceLocalDegree(ranked_ids.size());
            const size_t exact_threshold = 64;
            edges.reserve(work_ids.size() * 2);

            if (work_ids.size() <= exact_threshold)
            {
                std::vector<id_t> local_to_global;
                local_to_global.reserve(work_ids.size() + 1);
                std::vector<uint16_t> added_children;
                added_children.reserve(work_ids.size() + 1);
                std::vector<uint8_t> active;
                active.reserve(work_ids.size() + 1);

                auto insert_local = [&](id_t global_id) -> size_t
                {
                    size_t local_id = local_to_global.size();
                    local_to_global.push_back(global_id);
                    added_children.push_back(0);
                    active.push_back(1);
                    return local_id;
                };

                insert_local(p1_id);
                for (auto v : work_ids)
                {
                    float best_dist = std::numeric_limits<float>::max();
                    size_t best_parent_local = 0;
                    for (size_t local_id = 0; local_id < local_to_global.size(); ++local_id)
                    {
                        if (!active[local_id])
                        {
                            continue;
                        }
                        float cur_dist = getDist(v, local_to_global[local_id]);
                        if (cur_dist < best_dist)
                        {
                            best_dist = cur_dist;
                            best_parent_local = local_id;
                        }
                    }

                    id_t best_parent = local_to_global[best_parent_local];
                    edges.push_back({v, best_parent});
                    edges.push_back({best_parent, v});

                    ++added_children[best_parent_local];
                    if (added_children[best_parent_local] >= local_M)
                    {
                        active[best_parent_local] = 0;
                    }

                    insert_local(v);
                }
                return edges;
            }

            const size_t local_capacity = work_ids.size() + 1;
            const size_t local_insert_ef = std::max<size_t>(8, std::min<size_t>(64, local_capacity));
            auto local_hnsw = std::make_unique<HNSW_OODPG<T>>(metric_type, dim, local_capacity,
                                                              std::max<size_t>(2, std::min<size_t>(8, local_M)),
                                                              std::max<size_t>(4, local_M));

            std::vector<id_t> local_to_global;
            local_to_global.reserve(local_capacity);
            std::vector<uint16_t> added_children;
            added_children.reserve(local_capacity);
            std::vector<uint8_t> active;
            active.reserve(local_capacity);

            auto insert_local = [&](id_t global_id) -> size_t
            {
                size_t local_id = local_to_global.size();
                local_to_global.push_back(global_id);
                added_children.push_back(0);
                active.push_back(1);
                local_hnsw->InsertPoint(local_id, local_insert_ef, getData(global_id));
                return local_id;
            };

            insert_local(p1_id);
            for (auto v : work_ids)
            {
                size_t best_parent_local = 0;
                bool found_parent = false;
                size_t local_n = local_hnsw->n.load();
                if (local_n > 0)
                {
                    size_t tmp_ndc = 0;
                    size_t ef_search = std::max<size_t>(1, std::min<size_t>(local_n, static_cast<size_t>(10)));
                    auto local_res = local_hnsw->searchKnn(getData(v), 1, ef_search, tmp_ndc);
                    if (!local_res.empty())
                    {
                        size_t candidate_local = static_cast<size_t>(local_res.front().second);
                        if (candidate_local < local_to_global.size() && active[candidate_local])
                        {
                            best_parent_local = candidate_local;
                            found_parent = true;
                        }
                    }
                }

                if (!found_parent)
                {
                    float best_dist = std::numeric_limits<float>::max();
                    for (size_t local_id = 0; local_id < local_to_global.size(); ++local_id)
                    {
                        if (!active[local_id])
                        {
                            continue;
                        }
                        float cur_dist = getDist(v, local_to_global[local_id]);
                        if (cur_dist < best_dist)
                        {
                            best_dist = cur_dist;
                            best_parent_local = local_id;
                            found_parent = true;
                        }
                    }
                }

                id_t best_parent = local_to_global[best_parent_local];
                edges.push_back({v, best_parent});
                edges.push_back({best_parent, v});

                ++added_children[best_parent_local];
                if (added_children[best_parent_local] >= local_M && active[best_parent_local])
                {
                    active[best_parent_local] = 0;
                    local_hnsw->set_deleted(best_parent_local);
                }

                insert_local(v);
            }
            return edges;
        }

        void ConnectOOD(std::vector<std::pair<float, id_t>> gt, std::vector<std::pair<float, id_t>> IDk, size_t efc)
        {
            if (gt.empty() || IDk.empty())
            {
                return;
            }
            if (OODGraph.size() != max_elements)
            {
                OODGraph.resize(max_elements);
            }

            id_t p1_id = IDk.front().second;
            auto edges = enhanceConnectivityHNSW(gt, p1_id);
            if (edges.empty())
            {
                return;
            }
            std::sort(edges.begin(), edges.end(), [](const auto &a, const auto &b)
                      {
                          if (a.first != b.first)
                          {
                              return a.first < b.first;
                          }
                          return a.second < b.second; });
            edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

            size_t edge_idx = 0;
            while (edge_idx < edges.size())
            {
                id_t u = edges[edge_idx].first;
                size_t group_end = edge_idx;
                while (group_end < edges.size() && edges[group_end].first == u)
                {
                    ++group_end;
                }

                std::unique_lock<std::shared_mutex> lock(node_locks[u]);
                auto base_all = uniqueKeepOrder(extractNodeBaseNeighbors(Graph[u]));
                if (!base_all.empty())
                {
                    auto overlay = uniqueKeepOrder(extractNodeBaseNeighbors(OODGraph[u]));
                    const size_t overlay_limit = std::min<size_t>(efc, base_all.size());
                    if (overlay_limit > 0)
                    {
                        const size_t active_base_sz = (base_all.size() >= overlay.size()) ? (base_all.size() - overlay.size()) : 0;
                        std::unordered_set<id_t> force_active;
                        std::unordered_set<id_t> overlay_set(overlay.begin(), overlay.end());
                        bool changed = false;

                        for (size_t idx = edge_idx; idx < group_end; ++idx)
                        {
                            id_t v = edges[idx].second;
                            if (overlay_set.find(v) != overlay_set.end())
                            {
                                continue;
                            }

                            auto it_base = std::find(base_all.begin(), base_all.end(), v);
                            if (it_base != base_all.end())
                            {
                                size_t pos = static_cast<size_t>(it_base - base_all.begin());
                                if (pos >= active_base_sz)
                                {
                                    changed = force_active.insert(v).second || changed;
                                }
                                continue;
                            }

                            overlay.push_back(v);
                            overlay_set.insert(v);
                            changed = true;
                        }

                        if (changed)
                        {
                            rebuildNodeViews(u, base_all, overlay, force_active, overlay_limit);
                        }
                    }
                }

                edge_idx = group_end;
            }
        }

        std::vector<std::pair<float, id_t>> collectTopKFromVisited(const std::vector<std::pair<float, id_t>> &visited_nodes,
                                                                   size_t k)
        {
            std::vector<std::pair<float, id_t>> result;
            result.reserve(visited_nodes.size());
            for (const auto &item : visited_nodes)
            {
                if (!is_deleted(item.second))
                {
                    result.push_back(item);
                }
            }
            std::sort(result.begin(), result.end(), [](const auto &a, const auto &b)
                      {
                          if (a.first != b.first)
                          {
                              return a.first < b.first;
                          }
                          return a.second < b.second; });
            if (result.size() > k)
            {
                result.resize(k);
            }
            return result;
        }

        size_t countSettledNodes(const std::vector<std::pair<float, id_t>> &visited_nodes,
                                 float best_candidate_dist)
        {
            size_t cnt = 0;
            for (const auto &item : visited_nodes)
            {
                if (item.first < best_candidate_dist)
                {
                    ++cnt;
                }
            }
            return cnt;
        }

        template <typename PushNeighborFn>
        void expandTwoPhaseNode(id_t current_node_id,
                                T *query_data,
                                vl_type *visited_array,
                                vl_type visited_array_tag,
                                std::vector<std::pair<float, id_t>> &visited_nodes,
                                size_t &ndc,
                                PushNeighborFn &&push_neighbor)
        {
            std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
            push_neighbor([&](id_t candidate_id)
                          {
                              if (visited_array[candidate_id] == visited_array_tag)
                              {
                                  return;
                              }
                              visited_array[candidate_id] = visited_array_tag;
                              float dist = getQueryDist(candidate_id, query_data);
                              visited_nodes.push_back({dist, candidate_id});
                              ++ndc; });
        }

        template <typename HeapT>
        void updateTwoPhaseBoundHeap(HeapT &heap, size_t limit, id_t id, float dist)
        {
            if (limit == 0 || is_deleted(id))
            {
                return;
            }
            if (heap.size() < limit)
            {
                heap.push({dist, id});
                return;
            }
            auto worst = heap.top();
            if (dist < worst.first || (dist == worst.first && id < worst.second))
            {
                heap.pop();
                heap.push({dist, id});
            }
        }

        std::vector<std::pair<float, id_t>> runTwoPhaseSearch(T *query_data,
                                                              size_t k,
                                                              size_t w,
                                                              size_t phi,
                                                              size_t &ndc,
                                                              bool ID_flag,
                                                              std::vector<std::pair<float, id_t>> *phase_one_topk)
        {
            k = std::max<size_t>(1, k);
            w = std::max(w, k);
            phi = std::max(phi, k);

            Search_QuadHeap q0(k, visited_list_pool_);
            auto q = &q0;

            float entry_dist = getQueryDist(entry_point, query_data);
            q->push(entry_point, entry_dist, is_deleted(entry_point));
            q->set_visited(entry_point);

            size_t visited_cnt = 1;
            id_t linear_scan_cursor = 0;

            auto expand_base_neighbors = [&](id_t current_node_id)
            {
                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getNeighbors(current_node_id);
                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));
                        ++ndc;
                        ++visited_cnt;
                    }
                }
            };

            auto expand_ood_neighbors = [&](id_t current_node_id)
            {
                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getOODNeighbors(current_node_id);
                auto [IDouts, IDsz, IDst] = getNeighbors(current_node_id);

                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));
                        ++ndc;
                        ++visited_cnt;
                    }
                }

                int active_id_sz = IDsz - sz;
                if (active_id_sz < 0)
                    active_id_sz = 0;
                for (int i = IDst; i < IDst + active_id_sz; ++i)
                {
                    id_t candidate_id = IDouts[i];
                    if (i < IDst + active_id_sz - 1)
                    {
                        q->prefetch_visited_list(IDouts[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));
                        ++ndc;
                        ++visited_cnt;
                    }
                }
            };

            auto linear_supplement = [&]()
            {
                while (visited_cnt < phi && linear_scan_cursor < n)
                {
                    id_t candidate_id = linear_scan_cursor++;
                    if (q->is_visited(candidate_id))
                        continue;
                    q->set_visited(candidate_id);
                    float dist = getQueryDist(candidate_id, query_data);
                    q->push(candidate_id, dist, is_deleted(candidate_id));
                    ++ndc;
                    ++visited_cnt;
                }
            };

            while (!q->is_empty())
            {
                std::pair<float, id_t> current_node_pair = q->get_next_id();
                id_t current_node_id = current_node_pair.second;
                float candidate_dist = -current_node_pair.first;
                if (candidate_dist > q->get_dist_bound())
                {
                    break;
                }
                expand_base_neighbors(current_node_id);
            }

            if (phase_one_topk != nullptr)
            {
                *phase_one_topk = q->non_change_get_result(k);
            }

            q->setCandidate(w);

            if (ID_flag)
            {
                while (!q->is_empty())
                {
                    std::pair<float, id_t> current_node_pair = q->get_next_id();
                    id_t current_node_id = current_node_pair.second;
                    float candidate_dist = -current_node_pair.first;
                    if (candidate_dist > q->get_dist_bound())
                    {
                        break;
                    }
                    expand_base_neighbors(current_node_id);
                }
                auto result = q->get_result(k);
                q->releaseVisitedList();
                return result;
            }

            int ratio = static_cast<size_t>(n.load()) / phi;
            if (ratio < 3)
            {
                linear_supplement();
            }
            else
            {

                while (!q->is_empty())
                {
                    std::pair<float, id_t> current_node_pair = q->get_next_id();
                    id_t current_node_id = current_node_pair.second;
                    float candidate_dist = -current_node_pair.first;

                    if (candidate_dist > q->get_dist_bound())
                    {
                        if (visited_cnt < phi)
                        {
                            linear_supplement();
                        }
                        break;
                    }

                    expand_ood_neighbors(current_node_id);
                }

                if (visited_cnt < phi)
                {
                    linear_supplement();
                }
            }

            auto result = q->get_result(k);
            q->releaseVisitedList();
            return result;
        }

        std::vector<std::pair<float, id_t>> OODTwosearchKnn(T *query_data, size_t k, size_t ef, size_t &ndc, bool ID_flag)
        {
            size_t w = ID_flag ? std::max(k, ef) : k;
            size_t phi = std::max(k, ef);
            std::vector<std::pair<float, id_t>> phase_one_topk;
            return runTwoPhaseSearch(query_data, k, w, phi, ndc, ID_flag, &phase_one_topk);
        }

        std::vector<std::pair<float, id_t>> OODBeamsearchKnn(T *query_data, size_t k, size_t ef, size_t phi, size_t &ndc, bool ID_flag)
        {
            size_t w = std::max(k, ef);
            // size_t phi = phi;
            std::vector<std::pair<float, id_t>> phase_one_topk;
            return runTwoPhaseSearch(query_data, k, w, phi, ndc, ID_flag, &phase_one_topk);
        }

        std::vector<std::pair<float, id_t>> OODsearchKnn(T *query_data, size_t k, size_t ef, size_t efw, size_t &ndc, bool ID_flag, std::vector<std::pair<float, id_t>> &IDG)
        {
            size_t w = std::max(k, efw);
            size_t phi = std::max(k, ef);
            return runTwoPhaseSearch(query_data, k, w, phi, ndc, ID_flag, &IDG);
        }

        std::vector<std::pair<float, id_t>> searchKnn(T *query_data, size_t k, size_t ef, size_t &ndc)
        {
            size_t hop_limit = std::numeric_limits<int>::max();
            size_t hop = 0;
            if (ef < k)
            {
                hop_limit = ef;
                ef = k;
            }

            // Search_PriorityQueue q0(ef, visited_list_pool_);
            // Search_Array q0(ef, visited_list_pool_);
            Search_QuadHeap q0(ef, visited_list_pool_);
            auto q = &q0;

            float dist = getQueryDist(entry_point, query_data);
            q->push(entry_point, dist, is_deleted(entry_point));
            q->set_visited(entry_point);
            while (!q->is_empty())
            {
                if (hop > hop_limit)
                {
                    break;
                }
                std::pair<float, id_t> current_node_pair = q->get_next_id();
                id_t current_node_id = current_node_pair.second;

                float candidate_dist = -current_node_pair.first;
                bool flag_stop_search;
                flag_stop_search = candidate_dist > q->get_dist_bound();

                if (flag_stop_search)
                {
                    break;
                }
                hop += 1;
                // std::cout<<current_node_id<<" "<<candidate_dist<<"\n";
                std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
                auto [outs, sz, st] = getNeighbors(current_node_id);
                for (int i = st; i < st + sz; ++i)
                {
                    id_t candidate_id = outs[i];
                    if (i < st + sz - 1)
                    {
                        q->prefetch_visited_list(outs[i + 1]);
                    }
                    if (!q->is_visited(candidate_id))
                    {
                        q->set_visited(candidate_id);
                        float dist = getQueryDist(candidate_id, query_data);
                        q->push(candidate_id, dist, is_deleted(candidate_id));

                        ndc += 1;
                    }
                }
            }
            q->releaseVisitedList();
            auto res = q->get_result(k);
            return res;
        }

        void printGraphInfo()
        {
            double avg_outdegree = 0;
            double avg_capacity = 0;

            std::cout << "current number of elements: " << n << "\n";
            std::cout << "max number of elements: " << max_elements << "\n";

            for (int i = 0; i < n; ++i)
            {
                avg_outdegree += GET_SZ((uint8_t *)Graph[i].neighbors);
                avg_capacity += GET_CAPACITY((uint8_t *)Graph[i].neighbors);
            }
            avg_outdegree /= n;
            avg_capacity /= n;
            std::cout << "Average out-degree: " << avg_outdegree << "\n";
            std::cout << "Average Capacity: " << avg_capacity << "\n";
            std::cout << "entry point: " << entry_point << "\n";
            if (OODGraph.size() == n)
            {
                for (int i = 0; i < n; ++i)
                {
                    avg_outdegree += GET_SZ((uint8_t *)OODGraph[i].neighbors);
                    avg_capacity += GET_CAPACITY((uint8_t *)OODGraph[i].neighbors);
                }
                avg_outdegree /= n;
                avg_capacity /= n;
                std::cout << "Average OOD out-degree: " << avg_outdegree << "\n";
                std::cout << "Average OOD Capacity: " << avg_capacity << "\n";
                std::cout << "entry point: " << entry_point << "\n";
            }
        }
    };

}