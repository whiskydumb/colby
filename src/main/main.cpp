#include "core/core.hpp"

int main() {
	return colby::core::half(1.0F) == 0x3C00 && colby::core::RATE_DEFAULT.hz() == 60 ? 0 : 1;
}
