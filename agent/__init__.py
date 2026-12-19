"""NetSathi ISP AI agent package.

Stdlib-first monitoring, rule/model diagnosis, a safety-gated playbook
executor, a SQLite incident store, and the monitoring loop.
"""

__all__ = ["FAULTS", "__version__"]
__version__ = "2.0.0"

FAULTS = (
    "pppoe_auth_failure",
    "pppoe_server_down",
    "dhcp_pool_exhausted",
    "nat_masquerade_missing",
    "queue_bandwidth_saturation",
    "hotspot_login_failure",
    "radius_auth_failure",
    "interface_flapping",
    "router_cpu_overload",
    "router_memory_exhaustion",
    "dns_failure",
    "uplink_down",
    "ip_conflict",
    "arp_issue",
    "firewall_misconfig",
    "ntp_clock_drift",
    "firmware_bug",
    "nginx_down",
    "apache_down",
    "disk_full",
    "mysql_down",
    "high_load_linux",
    "port_conflict",
    "wifi_channel_interference",
    "wifi_weak_signal",
    "wifi_client_storm",
    "fiber_signal_loss",
)
