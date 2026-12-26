// flint_gguf.hpp - cleanroom GGUF v3 header reader (mmap, no ggml, no llama.cpp).
//
// Reads the header, the metadata key/value block and the tensor directory of one GGUF file, and
// maps the tensor data read-only. Tensor payloads are never touched by the reader itself.
// Multi-shard files are opened through Model::open, which merges the tensor directories of every
// shard and keeps a pointer to the file each tensor lives in.
//
// Only the container format is implemented here: the type-size table covers the GGUF tensor types
// Flint knows the block geometry of, and every other type is reported as unknown rather than guessed.
// `known` says the size is known; flint_quant_decode.hpp is the authority on which of those types
// the reference and GPU lanes can actually decode.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace flint {

// ---- tensor types ----------------------------------------------------------------------------------

struct TypeInfo {
    const char* name;
    uint32_t block;       // elements per block
    uint32_t bytes;       // bytes per block
    bool known;           // false when the size of this type is not known here
};

inline TypeInfo type_info(uint32_t t) {
    switch (t) {
    case 0: return {"F32", 1, 4, true};
    case 1: return {"F16", 1, 2, true};
    case 2: return {"Q4_0", 32, 18, true};
    case 3: return {"Q4_1", 32, 20, true};
    case 4: return {"Q4_2", 32, 0, false};
    case 5: return {"Q4_3", 32, 0, false};
    case 6: return {"Q5_0", 32, 22, true};
    case 7: return {"Q5_1", 32, 24, true};
    case 8: return {"Q8_0", 32, 34, true};
    case 9: return {"Q8_1", 32, 36, true};
    case 10: return {"Q2_K", 256, 84, true};
    case 11: return {"Q3_K", 256, 110, true};
    case 12: return {"Q4_K", 256, 144, true};
    case 13: return {"Q5_K", 256, 176, true};
    case 14: return {"Q6_K", 256, 210, true};
    case 15: return {"Q8_K", 256, 292, true};
    case 16: return {"IQ2_XXS", 256, 66, true};
    case 17: return {"IQ2_XS", 256, 74, true};
    case 18: return {"IQ3_XXS", 256, 98, true};
    case 19: return {"IQ1_S", 256, 50, true};
    case 20: return {"IQ4_NL", 32, 18, true};
    case 21: return {"IQ3_S", 256, 110, true};
    case 22: return {"IQ2_S", 256, 82, true};
    case 23: return {"IQ4_XS", 256, 136, true};
    case 24: return {"I8", 1, 1, true};
    case 25: return {"I16", 1, 2, true};
    case 26: return {"I32", 1, 4, true};
    case 27: return {"I64", 1, 8, true};
    case 28: return {"F64", 1, 8, true};
    case 29: return {"IQ1_M", 256, 56, true};
    case 30: return {"BF16", 1, 2, true};
    case 31: return {"Q4_0_4_4", 32, 0, false};
    case 32: return {"Q4_0_4_8", 32, 0, false};
    case 33: return {"Q4_0_8_8", 32, 0, false};
    case 34: return {"TQ1_0", 256, 54, true};
    case 35: return {"TQ2_0", 256, 66, true};
    case 36: return {"IQ4_NL_4_4", 32, 0, false};
    case 37: return {"IQ4_NL_4_8", 32, 0, false};
    case 38: return {"IQ4_NL_8_8", 32, 0, false};
    case 39: return {"MXFP4", 32, 17, true};
    case 40: return {"NVFP4", 16, 9, true};
    default: return {"unknown", 0, 0, false};
    }
}

// ---- metadata values -------------------------------------------------------------------------------

struct MetaValue {
    // The values are the GGUF metadata type ids; do not reorder them.
    enum class Kind : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, Bool, String, Array, U64, I64, F64 };

    Kind kind = Kind::U32;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
    Kind array_of = Kind::U32;             // element kind when kind == Array
    std::vector<MetaValue> items;

    bool is_number() const { return kind != Kind::String && kind != Kind::Array; }
    double as_double() const {
        switch (kind) {
        case Kind::U8:
        case Kind::U16:
        case Kind::U32:
        case Kind::U64: return static_cast<double>(u);
        case Kind::I8:
        case Kind::I16:
        case Kind::I32:
        case Kind::I64: return static_cast<double>(i);
        case Kind::F32:
        case Kind::F64: return f;
        case Kind::Bool: return b ? 1.0 : 0.0;
        default: return 0.0;
        }
    }
    uint64_t as_u64() const { return is_number() ? static_cast<uint64_t>(as_double()) : 0; }
    const char* kind_name() const {
        switch (kind) {
        case Kind::U8: return "u8";
        case Kind::I8: return "i8";
        case Kind::U16: return "u16";
        case Kind::I16: return "i16";
        case Kind::U32: return "u32";
        case Kind::I32: return "i32";
        case Kind::F32: return "f32";
        case Kind::Bool: return "bool";
        case Kind::String: return "string";
        case Kind::Array: return "array";
        case Kind::U64: return "u64";
        case Kind::I64: return "i64";
        case Kind::F64: return "f64";
        }
        return "?";
    }
};

inline const char* meta_kind_name(MetaValue::Kind k) {
    switch (k) {
    case MetaValue::Kind::U8: return "u8";
    case MetaValue::Kind::I8: return "i8";
    case MetaValue::Kind::U16: return "u16";
    case MetaValue::Kind::I16: return "i16";
    case MetaValue::Kind::U32: return "u32";
    case MetaValue::Kind::I32: return "i32";
    case MetaValue::Kind::F32: return "f32";
    case MetaValue::Kind::Bool: return "bool";
    case MetaValue::Kind::String: return "string";
    case MetaValue::Kind::Array: return "array";
    case MetaValue::Kind::U64: return "u64";
    case MetaValue::Kind::I64: return "i64";
    case MetaValue::Kind::F64: return "f64";
    }
    return "?";
}

// ---- tensors ---------------------------------------------------------------------------------------

struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;   // GGUF order: ne[0] varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;        // from the start of the tensor data area
    uint32_t shard = 0;         // index into Model::files()

    uint64_t elements() const {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return n;
    }
    // Rows are the trailing dimensions: a tensor with ne = [in, out] has `out` rows of `in` values.
    uint64_t row_width() const { return ne.empty() ? 0 : ne[0]; }
    uint64_t rows() const {
        if (ne.empty()) return 0;
        uint64_t n = 1;
        for (size_t k = 1; k < ne.size(); ++k) n *= ne[k];
        return n;
    }
    const char* type_name() const { return type_info(type).name; }
    uint64_t nbytes() const {
        const TypeInfo ti = type_info(type);
        if (!ti.known || ti.block == 0) return 0;
        const uint64_t n = elements();
        if (n % ti.block != 0) return 0;
        return (n / ti.block) * ti.bytes;
    }
};

// ---- one file --------------------------------------------------------------------------------------

class GgufFile {
public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile() { close(); }

    void open(const std::string& path);
    void close();

    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t file_size() const { return size_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t alignment() const { return alignment_; }
    const std::map<std::string, MetaValue>& meta() const { return meta_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }

    // Pointer to a tensor's payload, bounds-checked against the file. Throws when the tensor's type
    // size is unknown or the payload would run past the end of the file.
    const uint8_t* payload(const Tensor& t) const;

private:
    void need(uint64_t n) const {
        if (pos_ + n > size_) {
            throw std::runtime_error("GGUF header runs past the end of " + path_ + " (at byte " + std::to_string(pos_) +
                                     ", wanted " + std::to_string(n) + ", file is " + std::to_string(size_) + " bytes)");
        }
    }
    template <class T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string read_string();
    MetaValue read_value(MetaValue::Kind kind);

    std::string path_;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
    const uint8_t* base_ = nullptr;
    uint32_t version_ = 0;
    uint64_t data_start_ = 0;
    uint64_t alignment_ = 32;
    std::map<std::string, MetaValue> meta_;
    std::vector<Tensor> tensors_;
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

inline std::string GgufFile::read_string() {
    const uint64_t n = read<uint64_t>();
    need(n);
    std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
    pos_ += n;
    return s;
}

inline MetaValue GgufFile::read_value(MetaValue::Kind kind) {
    MetaValue v;
    v.kind = kind;
    switch (kind) {
    case MetaValue::Kind::U8: v.u = read<uint8_t>(); break;
    case MetaValue::Kind::I8: v.i = read<int8_t>(); break;
    case MetaValue::Kind::U16: v.u = read<uint16_t>(); break;
    case MetaValue::Kind::I16: v.i = read<int16_t>(); break;
    case MetaValue::Kind::U32: v.u = read<uint32_t>(); break;
    case MetaValue::Kind::I32: v.i = read<int32_t>(); break;
    case MetaValue::Kind::F32: v.f = read<float>(); break;
    case MetaValue::Kind::Bool: v.b = read<uint8_t>() != 0; break;
    case MetaValue::Kind::String: v.s = read_string(); break;
    case MetaValue::Kind::U64: v.u = read<uint64_t>(); break;
    case MetaValue::Kind::I64: v.i = read<int64_t>(); break;
    case MetaValue::Kind::F64: v.f = read<double>(); break;
    case MetaValue::Kind::Array: {
        const uint32_t elem = read<uint32_t>();
        const uint64_t count = read<uint64_t>();
        if (elem > 12) throw std::runtime_error("unknown GGUF metadata array element type " + std::to_string(elem));
        v.array_of = static_cast<MetaValue::Kind>(elem);
        if (elem == 9) throw std::runtime_error("nested GGUF metadata arrays are not supported");
        if (count > (size_ - pos_) / 1 + 1) throw std::runtime_error("GGUF metadata array is larger than the file");
        v.items.reserve(static_cast<size_t>(std::min<uint64_t>(count, 1u << 20)));
        for (uint64_t k = 0; k < count; ++k) v.items.push_back(read_value(v.array_of));
        break;
    }
    }
    return v;
}

inline void GgufFile::open(const std::string& path) {
    close();
    path_ = path;
#if defined(_WIN32)
    file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(file_, &sz)) throw std::runtime_error("cannot size " + path);
    size_ = static_cast<uint64_t>(sz.QuadPart);
    map_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map_) throw std::runtime_error("cannot map " + path);
    base_ = static_cast<const uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0));
    if (!base_) throw std::runtime_error("cannot map " + path);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("cannot size " + path);
    size_ = static_cast<uint64_t>(st.st_size);
    void* p = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    base_ = static_cast<const uint8_t*>(p);
#endif

    pos_ = 0;
    if (size_ < 24) throw std::runtime_error(path + " is too small to be a GGUF file");
    const uint32_t magic = read<uint32_t>();
    if (magic != 0x46554747u) throw std::runtime_error(path + " is not a GGUF file (bad magic)");
    version_ = read<uint32_t>();
    if (version_ < 2 || version_ > 3) throw std::runtime_error(path + ": unsupported GGUF version " + std::to_string(version_));
    const uint64_t tensor_count = read<uint64_t>();
    const uint64_t kv_count = read<uint64_t>();

    for (uint64_t k = 0; k < kv_count; ++k) {
        const std::string key = read_string();
        const uint32_t type = read<uint32_t>();
        if (type > 12) throw std::runtime_error(path + ": unknown metadata type " + std::to_string(type) + " for key " + key);
        meta_[key] = read_value(static_cast<MetaValue::Kind>(type));
    }

    auto it = meta_.find("general.alignment");
    if (it != meta_.end() && it->second.is_number()) {
        const uint64_t a = it->second.as_u64();
        if (a == 0 || (a & (a - 1)) != 0) throw std::runtime_error(path + ": general.alignment is not a power of two");
        alignment_ = a;
    }

    tensors_.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 1u << 22)));
    for (uint64_t k = 0; k < tensor_count; ++k) {
        Tensor t;
        t.name = read_string();
        const uint32_t n_dims = read<uint32_t>();
        if (n_dims > 8) throw std::runtime_error(path + ": tensor " + t.name + " has " + std::to_string(n_dims) + " dimensions");
        t.ne.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) t.ne[d] = read<uint64_t>();
        t.type = read<uint32_t>();
        t.offset = read<uint64_t>();
        tensors_.push_back(std::move(t));
    }

    const uint64_t rem = alignment_ - 1;
    data_start_ = (pos_ + rem) & ~rem;
    if (data_start_ > size_) throw std::runtime_error(path + ": tensor data starts past the end of the file");
}

inline void GgufFile::close() {
#if defined(_WIN32)
    if (base_) UnmapViewOfFile(base_);
    if (map_) CloseHandle(map_);
    if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    file_ = INVALID_HANDLE_VALUE;
    map_ = nullptr;
#else
    if (base_) ::munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(size_));
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    size_ = 0;
    pos_ = 0;
    meta_.clear();
    tensors_.clear();
}

inline const uint8_t* GgufFile::payload(const Tensor& t) const {
    const uint64_t n = t.nbytes();
    if (n == 0) throw std::runtime_error("tensor " + t.name + " has type " + t.type_name() + ", whose size is not known");
    if (t.offset > size_ || data_start_ + t.offset + n > size_) {
        throw std::runtime_error("tensor " + t.name + " runs past the end of " + path_);
    }
    return base_ + data_start_ + t.offset;
}

// ---- a model: one or more shards -------------------------------------------------------------------

class Model {
public:
    // Opens `path` and, when the file declares a split, every sibling shard next to it.
    static Model open(const std::string& path);

    const std::vector<std::unique_ptr<GgufFile>>& files() const { return files_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }
    const Tensor* find(const std::string& name) const;
    const uint8_t* payload(const Tensor& t) const { return files_[t.shard]->payload(t); }

    // Metadata of the first shard, which carries the model's keys.
    const std::map<std::string, MetaValue>& meta() const { return files_.front()->meta(); }
    bool has_meta(const std::string& key) const { return meta().count(key) != 0; }
    uint64_t meta_u64(const std::string& key, uint64_t fallback) const;
    double meta_f64(const std::string& key, double fallback) const;
    std::string meta_str(const std::string& key, const std::string& fallback) const;

    std::string architecture() const { return meta_str("general.architecture", ""); }
    std::string name() const { return meta_str("general.name", ""); }

private:
    std::vector<std::unique_ptr<GgufFile>> files_;
    std::vector<Tensor> tensors_;
    std::map<std::string, size_t> index_;
};

inline Model Model::open(const std::string& path) {
    Model m;
    auto first = std::make_unique<GgufFile>();
    first->open(path);
    const auto split_it = first->meta().find("split.count");
    const uint64_t split_count =
        (split_it != first->meta().end() && split_it->second.is_number()) ? split_it->second.as_u64() : 1;

    std::vector<std::string> paths{path};
    if (split_count > 1) {
        // Shard names end in "-00001-of-00003.gguf". Rebuild the pattern from the first shard.
        const size_t dash = path.find_last_of('-');
        const size_t of = path.find("-of-", dash == std::string::npos ? 0 : dash);
        if (dash == std::string::npos || of == std::string::npos) {
            throw std::runtime_error(path + " declares a split but its name does not carry the shard pattern");
        }
        const std::string prefix = path.substr(0, dash + 1);
        const std::string suffix = path.substr(of);
        const uint64_t width = of - dash - 1;
        paths.clear();
        for (uint64_t k = 1; k <= split_count; ++k) {
            std::string num = std::to_string(k);
            if (num.size() < width) num = std::string(width - num.size(), '0') + num;
            paths.push_back(prefix + num + suffix);
        }
    }

    for (size_t s = 0; s < paths.size(); ++s) {
        std::unique_ptr<GgufFile> f = (s == 0) ? std::move(first) : std::make_unique<GgufFile>();
        if (s != 0) f->open(paths[s]);
        for (Tensor t : f->tensors()) {
            t.shard = static_cast<uint32_t>(s);
            if (m.index_.count(t.name)) continue;   // a repeated name across shards: first wins
            m.index_[t.name] = m.tensors_.size();
            m.tensors_.push_back(std::move(t));
        }
        m.files_.push_back(std::move(f));
    }
    return m;
}

inline const Tensor* Model::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

inline uint64_t Model::meta_u64(const std::string& key, uint64_t fallback) const {
    auto it = meta().find(key);
    return (it == meta().end() || !it->second.is_number()) ? fallback : it->second.as_u64();
}

inline double Model::meta_f64(const std::string& key, double fallback) const {
    auto it = meta().find(key);
    return (it == meta().end() || !it->second.is_number()) ? fallback : it->second.as_double();
}

inline std::string Model::meta_str(const std::string& key, const std::string& fallback) const {
    auto it = meta().find(key);
    return (it == meta().end() || it->second.kind != MetaValue::Kind::String) ? fallback : it->second.s;
}

}  // namespace flint
