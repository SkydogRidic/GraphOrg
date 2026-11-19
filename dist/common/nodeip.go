package common

import (
	"net"
	"strings"
)

// GetCurrentNodeIP returns the IP that identifies this node.
// If Config.Nodeip is set (single-machine simulation), use it directly;
// otherwise scan network interfaces for the first non-loopback IPv4 in the
// 12.x.x.x range (the convention used by the original multi-machine setup).
func GetCurrentNodeIP() string {
	if Config.Nodeip != "" {
		return Config.Nodeip
	}
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return ""
	}
	for _, address := range addrs {
		if ipnet, ok := address.(*net.IPNet); ok && !ipnet.IP.IsLoopback() {
			if ipnet.IP.To4() != nil {
				ip := ipnet.IP.String()
				if strings.HasPrefix(ip, "12.") {
					return ip
				}
			}
		}
	}
	return ""
}
