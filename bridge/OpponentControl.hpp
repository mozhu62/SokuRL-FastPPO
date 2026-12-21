#pragma once
#include <Scenes.hpp>
namespace SokuOpponent {
bool initialize();
void apply(bool menu = false);
void applySelect(SokuLib::Select *scene);
void close();
}
