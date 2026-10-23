# Prior-Free Indexing for Cross-Modal Vector Search

## Building Instruction

### Prerequisites

- AVX-512
- GCC 10.1.0+ with OpenMP
- CMAKE 3.0+
- BOOST 1.55+

### Compile

```bash
$ mkdir build && cd build
$ cmake ..
$ make
```

## Usage

### Datasets

We support the `*.fbin` and `*.ibin` formats for datasets, which start with two 32-bit integers representing the number of vectors and dimension, followed by all vectors stored sequentially.

The datasets can be downloaded and prepared by the transcripts in [RoarGraph](https://github.com/matchyc/RoarGraph).

### Building Proximity Graph for ID Queries

```shell
./test/build_id_hnsw --base_data_path base_data_path \
--result_hnsw_index_path hnsw_index_path \
--metric ip_rabitq \
--M ${M} --efC ${efC} --b_bits 8
```

+ `base_data_path` is the path of the base dataset.
+ `hnsw_index_path` is the path used to store the HNSW index.
+ `M` is the parameter to control the out-degree of each node.
+ `efC` is the parameter used to control the $k$-ANN search quality during index construction.

<details>
<summary>Example commands for Text-to-Image</summary>

```bash
M=32
efC=500
./test/build_id_hnsw --base_data_path ./data/t2i-10M/base.10M.fbin \
--result_hnsw_index_path ./index/t2i10M_HNSW_our_M${M}_efC${efC}.index \
--metric ip_rabitq \
--M ${M} --efC ${efC} --b_bits 8
```
</details>

### Processing Queries and Augmenting Proximity Graph


```shell
./test/test_ood_hnsw \
--train_query_path train_query_path \
--train_gt_path train_gt_path \
--base_graph_path ./index/t2i10M_HNSW_our_M${M}_efC${efC}.index --ID \
--metric ip_rabitq --ef ${efw} --M ${M}--batch_size ${batchSZ} \
--result_index_path ./index/t2i10M_index_our_M${M}_efC${efC}_SZ${batchSZ}.index
```

+ `train_query_path` is the path of the train OOD queries.
+ `train_gt_path` is the path of ground-truth $k$-NN of train OOD queries, which are used to evaluate the quality.
+ `batchSZ` is the parameter to control the size of batch processing.
+ `M` is the parameter to control the out-degree of each node.
+ `efw` is the beam width during search, a parameter to control the search quality.
+ `efC` is the parameter used to build the proximity graph for ID queries previously.

<details>
<summary>Example commands for Text-to-Image</summary>

```bash
M=32
efC=500
batchSZ=32
efw=5000
./test/test_ood_hnsw \
--train_query_path ./data/t2i-10M/query.train.10M.fbin \
--train_gt_path ./data/t2i-10M/gt.train-1000.bin \
--base_graph_path ./index/t2i10M_HNSW_our_M${M}_efC${efC}.index --ID \
--metric ip_rabitq --ef ${efw} --M ${M}--batch_size ${batchSZ} \
--result_index_path ./index/t2i10M_index_our_M${M}_efC${efC}_SZ${batchSZ}.index
```
</details>