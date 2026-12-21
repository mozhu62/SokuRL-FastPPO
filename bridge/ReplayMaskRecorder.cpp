#include "ReplayMaskRecorder.hpp"
#include <Windows.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <io.h>
#include <vector>

namespace {
    bool readMemory(std::uint32_t address, void *target, std::size_t size) {
        __try { std::memcpy(target, reinterpret_cast<const void *>(address), size); return true; }
        __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
    }
    std::uint32_t pointer(std::uint32_t address) {
        std::uint32_t out = 0;
        return readMemory(address, &out, 4) ? out : 0;
    }
    bool commit(FILE *&file) {
        if (!file) return false;
        const bool ok = std::fflush(file) == 0 && _commit(_fileno(file)) == 0;
        const bool closed = std::fclose(file) == 0;
        file = nullptr;
        return ok && closed;
    }
}

namespace SokuPpo {
    bool ReplayMaskRecorder::initialize() {
        close();
        wchar_t path[32768]{};
        const auto size = GetEnvironmentVariableW(L"SOKU_MASK_EVIDENCE_PATH", path, 32768);
        enabled_ = size != 0;
        if (!enabled_) return true;
        if (size >= 32768) return false;
        path_ = path;
        // 独立旁路文件，不改变原二进制训练格式，也不覆盖旧采集。
        for (const auto &suffix : {L".bin", L".bin.part", L".meta.jsonl", L".meta.jsonl.part", L".done.json"})
            if (GetFileAttributesW((path_+suffix).c_str()) != INVALID_FILE_ATTRIBUTES) return false;
        if (_wfopen_s(&frames_, (path_+L".bin.part").c_str(), L"wb") ||
            _wfopen_s(&metadata_, (path_+L".meta.jsonl.part").c_str(), L"wb")) return false;
        setvbuf(frames_, nullptr, _IOFBF, 1 << 20);
        setvbuf(metadata_, nullptr, _IOFBF, 1 << 16);
        const std::uint32_t header[] = {1, sizeof(ReplayMaskFrame)};
        return std::fwrite("SOKUMSK1", 1, 8, frames_) == 8 &&
            std::fwrite(header, sizeof(header), 1, frames_) == 1;
    }

    std::uint32_t ReplayMaskRecorder::patterns(std::uint32_t player, std::uint32_t round) {
        const auto table = pointer(player+0x160);
        const auto key = static_cast<std::uint64_t>(round) << 32 | table;
        if (auto found = patternKeys_.find(key); found != patternKeys_.end()) return found->second;
        std::uint32_t header[3]{};
        if (!table || !readMemory(table, header, 12) || !header[1] || !header[2] || header[2] > 2048) return 0;
        const auto head = header[1];
        std::vector<std::uint32_t> pending{pointer(head+4)}, visited;
        std::vector<std::array<int, 3>> locks;
        while (!pending.empty()) {
            const auto node = pending.back(); pending.pop_back();
            if (node == head) continue;
            if (!node || visited.size() >= header[2] || std::find(visited.begin(), visited.end(), node) != visited.end()) return 0;
            std::uint32_t raw[6]{};
            if (!readMemory(node, raw, 24) || reinterpret_cast<unsigned char *>(raw)[21] || !raw[4]) return 0;
            short values[2]{};
            if (!readMemory(raw[4]+0x10, values, 4)) return 0;
            locks.push_back({static_cast<int>(raw[3]), values[0], values[1]});
            visited.push_back(node); pending.push_back(raw[0]); pending.push_back(raw[2]);
        }
        if (visited.size() != header[2]) return 0;
        const auto id = ++nextKey_;
        std::fprintf(metadata_, "{\"kind\":\"locks\",\"key\":%u,\"rows\":[", id);
        bool first = true;
        for (const auto &row : locks) { std::fprintf(metadata_, "%s[%d,%d,%d]", first ? "" : ",", row[0], row[1], row[2]); first = false; }
        std::fprintf(metadata_, "]}\n");
        patternKeys_[key] = id;
        return id;
    }

    std::uint32_t ReplayMaskRecorder::sequences(std::uint32_t player, int block, std::uint32_t round) {
        auto address = pointer(player+0x15C);
        const auto key = static_cast<std::uint64_t>(round) << 48 | static_cast<std::uint64_t>(block & 0xFFFF) << 32 | address;
        if (auto found = sequenceKeys_.find(key); found != sequenceKeys_.end()) return found->second;
        struct Row { int block, move, lock; bool loop; std::vector<std::array<std::int32_t, 2>> poses; };
        std::vector<Row> rows;
        std::vector<std::uint32_t> seen;
        for (int index = 0; address && index < 16; ++index) {
            if (std::find(seen.begin(), seen.end(), address) != seen.end()) break;
            seen.push_back(address);
            std::uint32_t raw[8]{};
            if (!readMemory(address, raw, 32) || !(raw[1] < raw[2] && raw[2] <= raw[3]) ||
                (raw[2]-raw[1]) % 0xA8 || (raw[2]-raw[1])/0xA8 > 2048) return 0;
            short locks[2]{}; std::memcpy(locks, &raw[4], 4);
            Row row{block+index, locks[0], locks[1], (raw[5] & 255) != 0, {}};
            for (auto pose = raw[1]; pose < raw[2]; pose += 0xA8) {
                short duration = 0; std::uint32_t flags = 0;
                if (!readMemory(pose+8, &duration, 2) || !readMemory(pose+0x4C, &flags, 4)) return 0;
                // 核验档案保留游戏原值；不能因后续动画的特殊时长丢弃当前帧全部实时证据。
                row.poses.push_back({duration, static_cast<std::int32_t>(flags)});
            }
            rows.push_back(std::move(row)); address = raw[7];
        }
        if (rows.empty()) return 0;
        const auto id = ++nextKey_;
        std::fprintf(metadata_, "{\"kind\":\"sequences\",\"key\":%u,\"rows\":[", id);
        bool first = true;
        for (const auto &row : rows) {
            std::fprintf(metadata_, "%s[%d,%d,%d,%s,[", first ? "" : ",", row.block, row.move, row.lock, row.loop ? "true" : "false"); first = false;
            bool poseFirst = true;
            for (const auto &pose : row.poses) { std::fprintf(metadata_, "%s[%d,%u]", poseFirst ? "" : ",", pose[0], static_cast<unsigned>(pose[1])); poseFirst = false; }
            std::fprintf(metadata_, "]]");
        }
        std::fprintf(metadata_, "]}\n");
        sequenceKeys_[key] = id;
        return id;
    }

    void ReplayMaskRecorder::observe(const SokuData::StatePayload &s, const SokuDataBridge::ReplayResources &resources, const CombatEvidence &combat) {
        if (!enabled_ || failed_ || !frames_ || !s.inBattle || s.battleSubMode != 2) return;
        const int side = s.left.characterId == 0 && s.right.characterId != 0 ? 0 : s.right.characterId == 0 && s.left.characterId != 0 ? 1 : -1;
        if (side < 0 || !combat.available) {
            std::fprintf(metadata_, "{\"kind\":\"capture_failure\",\"frame\":%u,\"round\":%d,\"side\":%d,\"capabilities\":%u,\"left_action\":%u,\"right_action\":%u}\n",
                s.battleFrame, s.currentRound, side, combat.capabilities, s.left.action, s.right.action);
            failed_ = true; return;
        }
        const auto input = captureInputDebug(s);
        const auto &p = side ? s.right : s.left;
        const auto &other = side ? s.left : s.right;
        const auto &resource = side ? resources.right : resources.left;
        ReplayMaskFrame row{};
        row.serial = s.sampleSerial; row.combat = combat.players[side]; row.input = input.players[side];
        if (!row.input.available) {
            std::fprintf(metadata_, "{\"kind\":\"input_capture_failure\",\"frame\":%u}\n", s.battleFrame);
            failed_ = true; return;
        }
        const auto address = row.combat.address;
        const auto lockKey = patterns(address, s.currentRound), sequenceKey = sequences(address, p.actionBlockId, s.currentRound);
        float ground = 0, gravity = 0;
        const int x = std::clamp(static_cast<int>(p.positionX+.5f), 0, 1279);
        const bool valid = lockKey && sequenceKey && readMemory(0x8971D8+x*4, &ground, 4) && readMemory(address+0x100, &gravity, 4);
        const std::int32_t fields[] = {static_cast<int>(s.battleFrame), s.currentRound, side,
            static_cast<int>(p.action), static_cast<int>(p.actionBlockId), static_cast<int>(p.actionFrameCount),
            static_cast<int>(p.animationCounter), static_cast<int>(p.animationSubFrame), static_cast<int>(p.frameFlags), static_cast<int>(p.frameDataAvailable),
            static_cast<int>(p.attackFlags), static_cast<int>(p.hitstop), p.currentSpirit, p.maxSpirit, p.hp, other.hp,
            p.direction, s.activeWeather, static_cast<int>(p.totalObjectCount), p.score, s.matchState, s.battleMode,
            p.characterId, other.characterId, static_cast<int>(sequenceKey), static_cast<int>(lockKey), valid ? 1 : 0,
            static_cast<int>(other.action), static_cast<int>(other.frameFlags), static_cast<int>(other.frameDataAvailable),
            s.sceneId, static_cast<int>(resource.validMask), p.comboLimit};
        std::memcpy(row.fields, fields, sizeof(fields));
        const float values[] = {p.positionX, p.positionY, p.speedX, p.speedY, other.positionX, other.positionY,
            other.speedY, ground, gravity, other.speedX};
        std::memcpy(row.values, values, sizeof(values));
        for (int i = 0; i < 4; ++i) { row.skills[i] = resource.skills[i].variant; row.levels[i] = resource.skills[i].effectiveLevel; }
        if (!valid) std::fprintf(metadata_, "{\"kind\":\"metadata_capture_failure\",\"frame\":%u,\"action\":%u,\"block\":%u,\"sequence_key\":%u,\"lock_key\":%u}\n", s.battleFrame, p.action, p.actionBlockId, sequenceKey, lockKey);
        if (std::fwrite(&row, sizeof(row), 1, frames_) != 1 || !valid || std::ferror(metadata_)) failed_ = true;
        ++count_;
    }

    bool ReplayMaskRecorder::finish(bool complete) {
        if (!enabled_) return true;
        bool ok = complete && !failed_ && count_;
        ok = commit(frames_) && ok; ok = commit(metadata_) && ok;
        if (ok) ok = MoveFileExW((path_+L".bin.part").c_str(), (path_+L".bin").c_str(), MOVEFILE_WRITE_THROUGH) &&
            MoveFileExW((path_+L".meta.jsonl.part").c_str(), (path_+L".meta.jsonl").c_str(), MOVEFILE_WRITE_THROUGH);
        if (ok) {
            FILE *done = nullptr;
            ok = _wfopen_s(&done, (path_+L".done.json").c_str(), L"wb") == 0;
            if (ok) { std::fprintf(done, "{\"version\":1,\"frames\":%llu,\"row_bytes\":%u,\"complete\":true}\n", count_, static_cast<unsigned>(sizeof(ReplayMaskFrame))); ok = commit(done); }
        }
        enabled_ = false;
        return ok;
    }

    void ReplayMaskRecorder::close() {
        if (frames_) std::fclose(frames_);
        if (metadata_) std::fclose(metadata_);
        frames_ = metadata_ = nullptr; enabled_ = failed_ = false; count_ = 0; nextKey_ = 0;
        patternKeys_.clear(); sequenceKeys_.clear(); path_.clear();
    }
}
