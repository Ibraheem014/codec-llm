// cvl.h - .cvl model file format + minimal JSON parser + config
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------- JSON (minimal)
namespace cvljson {

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const std::string& k) const {
        for (auto& p : obj)
            if (p.first == k) return &p.second;
        return nullptr;
    }
    double asNum() const { return num; }
    int asInt() const { return (int)num; }
    const std::string& asStr() const { return str; }
};

inline void skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
}

inline std::string parseStr(const std::string& s, size_t& i) {
    std::string out;
    i++;  // opening quote
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[i + 1];
            i += 2;
            switch (c) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'u': {
                    // \uXXXX -> assume BMP, encode UTF-8
                    unsigned cp = 0;
                    for (int k = 0; k < 4 && i < s.size(); k++, i++) {
                        char h = s[i];
                        cp = cp * 16 + (h <= '9' ? h - '0' : (h | 32) - 'a' + 10);
                    }
                    if (cp < 0x80) out += (char)cp;
                    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
                    else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
                    break;
                }
                default: out += c; break;
            }
        } else {
            out += s[i++];
        }
    }
    i++;  // closing quote
    return out;
}

inline JVal parseValue(const std::string& s, size_t& i);

inline JVal parseValue(const std::string& s, size_t& i) {
    JVal v;
    skipWs(s, i);
    if (i >= s.size()) return v;
    char c = s[i];
    if (c == '{') {
        v.type = JVal::OBJ;
        i++;
        skipWs(s, i);
        if (i < s.size() && s[i] == '}') { i++; return v; }
        while (true) {
            skipWs(s, i);
            std::string key = parseStr(s, i);
            skipWs(s, i);
            i++;  // ':'
            JVal val = parseValue(s, i);
            v.obj.emplace_back(key, std::move(val));
            skipWs(s, i);
            if (i < s.size() && s[i] == ',') { i++; continue; }
            i++;  // '}'
            break;
        }
    } else if (c == '[') {
        v.type = JVal::ARR;
        i++;
        skipWs(s, i);
        if (i < s.size() && s[i] == ']') { i++; return v; }
        while (true) {
            v.arr.push_back(parseValue(s, i));
            skipWs(s, i);
            if (i < s.size() && s[i] == ',') { i++; continue; }
            i++;  // ']'
            break;
        }
    } else if (c == '"') {
        v.type = JVal::STR;
        v.str = parseStr(s, i);
    } else if (c == 't' || c == 'f') {
        v.type = JVal::BOOL;
        v.b = (c == 't');
        i += v.b ? 4 : 5;
    } else if (c == 'n') {
        v.type = JVal::NUL;
        i += 4;
    } else {
        v.type = JVal::NUM;
        size_t start = i;
        while (i < s.size() && (isdigit((unsigned char)s[i]) || s[i] == '-' || s[i] == '+' ||
                                s[i] == '.' || s[i] == 'e' || s[i] == 'E')) i++;
        v.num = strtod(s.substr(start, i - start).c_str(), nullptr);
    }
    return v;
}

inline JVal parse(const std::string& s) {
    size_t i = 0;
    return parseValue(s, i);
}

}  // namespace cvljson

// ---------------------------------------------------------------- .cvl model
enum DType { DT_BF16 = 0, DT_Q4G32 = 1, DT_Q4G64 = 2, DT_Q8 = 3, DT_BP6 = 4,
             DT_BP6I = 5, DT_BP6V31 = 6 };

enum Bp31Rot { ROT_NONE = 0, ROT_HAD = 1, ROT_RHT = 2 };
enum Bp31Cb  { CB_ENF6  = 0, CB_SYM6 = 1 };

inline int parse_rot(const std::string& s) {
    if (s == "had") return ROT_HAD;
    if (s == "rht") return ROT_RHT;
    return ROT_NONE;
}
inline int parse_cb(const std::string& s) {
    if (s == "sym6") return CB_SYM6;
    return CB_ENF6;
}

struct Config {
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, hd = 0, ffn = 0, vocab = 0;
    float eps = 1e-6f;
    double theta = 1e6;
    bool tie = false;
    int qkv_out = 0, o_in = 0;
    float attn_scale = 0.f;
};

struct TensorInfo {
    std::string name;
    bool rowmajor = false;
    int dtype = DT_BF16, group = 0, n_in = 0, n_out = 0;
    int rot = ROT_NONE, sb = 0, cb = CB_ENF6;
    std::vector<int> rht_signs;
    size_t offset = 0, bytes = 0;
    size_t codes_off = 0, scales_off = 0, mins_off = 0;
    size_t n_codes = 0, n_scales = 0, n_mins = 0;
};

struct CVLFile {
    Config cfg;
    std::string fmt, lm_fmt;
    int def_rot = ROT_NONE, def_sb = 0, def_cb = CB_ENF6;
    std::vector<int> def_rht_signs;
    std::map<std::string, TensorInfo> tensors;
    std::string path;
    size_t file_bytes = 0;

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "cvl: missing tensor '%s'\n", name.c_str());
            exit(1);
        }
        return it->second;
    }
    bool has(const std::string& name) const { return tensors.count(name) > 0; }

    static CVLFile load(const std::string& path) {
        CVLFile f;
        f.path = path;
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "cvl: cannot open %s\n", path.c_str()); exit(1); }
        char magic[4];
        if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "CVLM", 4) != 0) {
            fprintf(stderr, "cvl: bad magic in %s\n", path.c_str());
            exit(1);
        }
        uint32_t jlen = 0;
        if (fread(&jlen, 4, 1, fp) != 1) { fprintf(stderr, "cvl: bad header\n"); exit(1); }
        std::string js(jlen, 0);
        if (fread(&js[0], 1, jlen, fp) != jlen) { fprintf(stderr, "cvl: short header\n"); exit(1); }
#ifdef _WIN32
        _fseeki64(fp, 0, SEEK_END);
        f.file_bytes = (size_t)_ftelli64(fp);
#else
        fseeko(fp, 0, SEEK_END);
        f.file_bytes = (size_t)ftello(fp);
#endif
        fclose(fp);

        auto root = cvljson::parse(js);
        auto* c = root.find("config");
        f.cfg.hidden = (int)c->find("hidden")->asNum();
        f.cfg.layers = (int)c->find("layers")->asNum();
        f.cfg.heads = (int)c->find("heads")->asNum();
        f.cfg.kv_heads = (int)c->find("kv_heads")->asNum();
        f.cfg.hd = (int)c->find("hd")->asNum();
        f.cfg.ffn = (int)c->find("ffn")->asNum();
        f.cfg.vocab = (int)c->find("vocab")->asNum();
        f.cfg.eps = (float)c->find("eps")->asNum();
        f.cfg.theta = c->find("theta")->asNum();
        f.cfg.tie = c->find("tie")->b;
        f.cfg.qkv_out = (int)c->find("qkv_out")->asNum();
        f.cfg.o_in = (int)c->find("o_in")->asNum();
        f.cfg.attn_scale = 1.0f / sqrtf((float)f.cfg.hd);
        f.fmt = root.find("fmt")->asStr();
        f.lm_fmt = root.find("lm_fmt")->asStr();
        if (auto* rr = root.find("rot")) f.def_rot = parse_rot(rr->asStr());
        if (auto* rs = root.find("sb"))  f.def_sb = rs->asInt();
        if (auto* rc = root.find("cb"))  f.def_cb = parse_cb(rc->asStr());
        if (auto* rsig = root.find("rht_signs")) {
            for (auto& x : rsig->arr) f.def_rht_signs.push_back(x.asInt());
        }
        auto* ts = root.find("tensors");
        for (auto& p : ts->obj) {
            TensorInfo t;
            t.name = p.first;
            auto& e = p.second;
            t.dtype = (int)e.find("dtype")->asNum();
            t.group = (int)e.find("group")->asNum();
            t.n_in = (int)e.find("n_in")->asNum();
            t.n_out = (int)e.find("n_out")->asNum();
            t.offset = (size_t)e.find("offset")->asNum();
            t.bytes = (size_t)e.find("bytes")->asNum();
            t.codes_off = (size_t)e.find("codes_off")->asNum();
            t.scales_off = (size_t)e.find("scales_off")->asNum();
            t.mins_off = (size_t)e.find("mins_off")->asNum();
            t.n_codes = (size_t)e.find("n_codes")->asNum();
            t.n_scales = (size_t)e.find("n_scales")->asNum();
            t.n_mins = (size_t)e.find("n_mins")->asNum();
            auto* rm = e.find("rm");
            t.rowmajor = rm && rm->type == cvljson::JVal::NUM && rm->asNum() != 0;
            if (t.dtype == DT_BP6V31) {
                t.rot = f.def_rot;
                t.sb = f.def_sb;
                t.cb = f.def_cb;
                t.rht_signs = f.def_rht_signs;
                if (auto* er = e.find("rot")) t.rot = parse_rot(er->asStr());
                if (auto* es = e.find("sb"))  t.sb = es->asInt();
                if (auto* ec = e.find("cb"))  t.cb = parse_cb(ec->asStr());
                if (auto* esig = e.find("rht_signs")) {
                    t.rht_signs.clear();
                    for (auto& x : esig->arr) t.rht_signs.push_back(x.asInt());
                }
            }
            f.tensors[t.name] = t;
        }
        return f;
    }
};
