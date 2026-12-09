#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>

// reads exactly `count` elements of type T from a binary file; throws if missing or too short
template <typename T>
inline std::vector<T> read_binary_file(const std::string& path, size_t count)
{
	std::ifstream f(path, std::ios::binary);
	if (!f)
		throw std::runtime_error("Could not open file: " + path);

	std::vector<T> data(count);
	f.read(reinterpret_cast<char*>(data.data()), count * sizeof(T));
	if (!f)
		throw std::runtime_error("File too short (expected " + std::to_string(count * sizeof(T))
			+ " bytes): " + path);
	return data;
}