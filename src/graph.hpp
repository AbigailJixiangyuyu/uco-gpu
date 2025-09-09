#pragma once

#include "common.h"

#include <vector>
#include <queue>
#include <unordered_map>
#include <algorithm>

class Graph
{
public:
	std::vector<int> offs;
	std::vector<int> adj;
	std::vector<Float> probs;
	std::vector<int> cores;

	// �ڵ���� ����core����
	std::vector<int> nodes;
	int point; // �α�

	std::vector<Float> result;
	std::vector<int> virtual2RealMap;
#ifdef CHECK_RESULT
	std::vector<std::vector<Float>> yitaOrder;
#endif // CHECK_RESULT

	int vertixNumber, edgeNumber;
	int kmax;

	Graph(const char *filePath)
	{
		if (this->isFileBin(filePath))
		{
			this->readBin(filePath);
		}
		else
		{
			this->initByFile(filePath);
		}
	}

	void ComputeCore()
	{

		int visited = 0;

		int k = 0;
		std::vector<int> vec(vertixNumber + 1);

		std::queue<int> q;

		// init
		for (int i = 0; i < vertixNumber; i++)
		{
			cores[i] = (offs[i + 1] - offs[i]);
		}

		while (visited < vertixNumber)
		{

			for (int i = 0; i < vertixNumber; i++)
			{
				if (cores[i] == k)
				{
					// vec[e++] = i;
					q.push(i);
				}
			}

			while (!q.empty())
			{
				int u = q.front();
				q.pop();
				visited++;
				for (int j = offs[u]; j < offs[u + 1]; j++)
				{
					int v = adj[j];
					if (cores[v] > k)
					{
						cores[v]--;
						if (cores[v] == k)
						{
							q.push(v);
						}
					}
				}
			}

			k++;
		}
	}

	void SortCore()
	{
		for (int u = 0; u < vertixNumber; u++)
		{
			int deg = offs[u + 1] - offs[u];
			// pr("kmax = %d, cores[%d]=%d\n", kmax, u, cores[u]);
			kmax = std::max(kmax, cores[u]);
			// pr("cur kmax = %d\n", kmax);
			if (deg > 1)
			{
				std::vector<int> idx(deg);
				for (int i = 0; i < deg; i++)
				{
					idx[i] = offs[u] + i;
					// if (u == 6) {
					//	pr("adj[%d] is %d\n", offs[u] + i, adj[offs[u] + i]+1);
					// }
				}
				std::sort(idx.begin(), idx.end(), [this](int i, int j)
						  {
					//pr("i is %d, j is %d\n", i, j);
					return cores[adj[i]] > cores[adj[j]]; });

				std::vector<int> adjTmp(deg);
				std::vector<Float> probsTmp(deg);
				for (int i = 0; i < deg; ++i)
				{
					adjTmp[i] = adj[idx[i]];
					probsTmp[i] = probs[idx[i]];
				}

				for (int i = 0; i < deg; i++)
				{
					adj[offs[u] + i] = adjTmp[i];
					probs[offs[u] + i] = probsTmp[i];
					// if (u == 6) {
					//	pr("adj[%d] is %d\n", offs[u] +i, adj[offs[u] + i]+1);
					// }
				}
			}
		}
	}

	void ShowGraphBreifInfo()
	{
		pr("Nodes = %d, Egdes = %d\n", vertixNumber, edgeNumber);
	}

	void ShowGraph()
	{
		for (int i = 0; i < vertixNumber; i++)
		{
			pr("Node%d: ", i);
			for (int j = offs[i]; j < offs[i + 1]; j++)
			{
				pr("%d ", adj[j]);
			}
			pr("\n");
		}
	}

	// ��ȡ��ǰCoreֵ>=k�ĵ��������ÿ�δ����kֻ�ܼ�С��
	int GetCoreGtNum(int k)
	{
		int last_idx = point;
		++point;
		while (point < vertixNumber)
		{
			if (cores[nodes[point]] >= k)
			{
				last_idx = point;
			}
			else
			{
				break;
			}
			++point;
		}
		point = last_idx;
		return point + 1;
	}

	void ShowResult(int k, bool breif)
	{
		pr("Current k is %d\n", k);
		int cnt = 0;
		for (int i = 0; i < vertixNumber; ++i)
		{
			if (result[i] == F_ZERO)
			{
				if (!breif)
					pr("     ");
			}
			else
			{
				if (breif)
					++cnt;
				else
					pr("%.2f ", result[i]);
			}
		}
		if (breif)
		{
			pr("%d nodes has data", cnt);
		}
		pr("\n");
	}
#ifdef CHECK_RESULT
	void Copy2YitaOrder()
	{
		for (int i = 0; i < vertixNumber; ++i)
		{
			if (result[i] != F_ZERO)
			{
				yitaOrder[virtual2RealMap[i]].push_back(result[i]);
			}
		}
	}
	void ShowYitaOrder()
	{
		for (int i = 0; i < vertixNumber; i++)
		{
			pr("V%d\t", i + 1);
			for (int j = yitaOrder[i].size() - 1; j >= 0; j--)
			{
				pr("%.2lf ", yitaOrder[i][j]);
			}
			pr("\n");
		}
	}
#endif // CHECK_RESULT

private:
	void initSpace()
	{
		offs.resize(vertixNumber + 1);
		adj.resize(edgeNumber);
		probs.resize(edgeNumber);
		cores.resize(vertixNumber);

		nodes.resize(vertixNumber);
		result.resize(vertixNumber);
		virtual2RealMap.resize(vertixNumber);
		point = -1;
		kmax = 0;

#ifdef CHECK_RESULT
		yitaOrder.resize(vertixNumber);
#endif // CHECK_RESULT
	}

	void initByFile(const char *filePath)
	{
		if (freopen(filePath, "r", stdin) == nullptr)
		{
			perror("Failed to open");
			return;
		}

		std::cin >> vertixNumber >> edgeNumber;

		edgeNumber *= 2;
		this->initSpace();

		int u, v;
		Float val;
		std::unordered_map<int, std::vector<std::pair<int, Float>>> edgeMap;
		for (int i = 0; i < edgeNumber / 2; i++)
		{
			std::cin >> u >> v >> val;
			edgeMap[u].push_back(std::make_pair(v, val));
			edgeMap[v].push_back(std::make_pair(u, val));
		}

		fclose(stdin);

		int counter = 0;
		for (int i = 0; i < vertixNumber; i++)
		{
			offs[i] = counter;
			if (edgeMap.find(i) == edgeMap.end())
			{
				continue;
			}
			for (auto &it : edgeMap[i])
			{
				adj[counter] = it.first;
				probs[counter] = it.second;
				counter++;
				// pr("%d and %d has edge\n", i, it.first);
			}
		}
		offs[vertixNumber] = counter;
		// pr("%d", counter);
		pr("Current read file is %s\n", filePath);
	}

	void readBin(const char *filePath)
	{
		FILE *in = std::fopen(filePath, "rb");
		if (!in)
		{
			std::perror("fopen");
			return;
		}

		// 1. �� n��m
		int n;
		long long m;
		if (std::fread(&n, sizeof(int), 1, in) != 1 ||
			std::fread(&m, sizeof(long long), 1, in) != 1)
		{
			std::cerr << "Failed to read n or m\n";
			std::fclose(in);
			return;
		}
		// pr("n=%d m=%d\n", n, m);
		vertixNumber = n;
		edgeNumber = m;
		// if (m % 2 != 0)
		// {
		// 	std::cerr << "EdgeNumber error! m = " << m << std::endl;
		// 	std::fclose(in);
		// 	return;
		// }

		this->initSpace();

		// 2. ��������
		std::vector<int> deg(n);
		if (std::fread(deg.data(), sizeof(int), n, in) != size_t(n))
		{
			std::cerr << "Failed to read deg[]\n";
			std::fclose(in);
			return;
		}

		// 3. ����ƽ�����Ŀ��ڵ��б��� double �����б�
		std::vector<int> tmp_u(m);
		std::vector<double> tmp_p(m);
		if (std::fread(tmp_u.data(), sizeof(int), m, in) != size_t(m))
		{
			std::cerr << "Failed to read tmp_u[]\n";
			std::fclose(in);
			return;
		}
		if (std::fread(tmp_p.data(), sizeof(double), m, in) != size_t(m))
		{
			std::cerr << "Failed to read tmp_p[]\n";
			std::fclose(in);
			return;
		}
		std::fclose(in);

		// 4. ���� CSR �ṹ��offs��adj��probs
		offs[0] = 0;
		for (int i = 1; i <= n; ++i)
		{
			offs[i] = offs[i - 1] + deg[i - 1];
		}
		// ��֤��offs[n] Ӧ�õ��� m
		if (offs[n] != m)
		{
			std::cerr << "Error: sum(deg) != m  (" << offs[n] << " vs " << m << ")\n";
			return;
		}

		for (long long idx = 0; idx < m; ++idx)
		{
			adj[idx] = tmp_u[idx];
			probs[idx] = static_cast<Float>(tmp_p[idx]);
		}

		// for (int v = 0; v < 2; v++) {
		//	std::cout << "Node " << v << " has deg = " << deg[v] << " neighbors:\n";
		//	for (int eid = offs[v]; eid < offs[v + 1]; ++eid) {
		//		std::cout
		//			<< "    to = " << adj[eid]
		//			<< ", prob = " << probs[eid]
		//			<< "\n";
		//	}
		// }
	}

	bool isFileBin(const char *filename)
	{
		const char *ext = strrchr(filename, '.'); // �ҵ����һ�� '.'

		if (ext != nullptr)
		{
			if (strcmp(ext, ".bin") == 0)
			{
				return true;
			}
			else
			{
				return false;
			}
		}

		return false;
	}
};
