#pragma once

#include <InputManager.hpp>

namespace SokuPpo {
    bool initializeControl();
    void closeControl();
    void applyBattleControl();
    void applyResultControl();
    void applyMenuControl(SokuLib::KeymapManager *manager);
}
