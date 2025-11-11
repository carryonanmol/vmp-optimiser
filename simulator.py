import psycopg2
from datetime import datetime

# --- Database Connection Function ---
def connect_to_db():
    """Establishes a connection to the PostgreSQL database."""
    try:
        # !!! IMPORTANT !!!
        # Replace these with your actual database credentials
        conn = psycopg2.connect(
            dbname="vmp_optimizer_db",
            user="postgres",     # e.g., "postgres"
            password="anmol",
            host="localhost",
            port="5432"
        )
        return conn
    except psycopg2.OperationalError as e:
        print(f"Could not connect to the database: {e}")
        return None

# --- Data Logging Function ---
def log_pm_usage(cursor, physical_machines):
    """Logs the current resource usage of all PMs to the database."""
    log_time = datetime.now()
    for pm in physical_machines:
        sql = """
            INSERT INTO usage_logs (pm_id, cpu_usage_ghz, ram_usage_gb, log_time)
            VALUES (%s, %s, %s, %s);
        """
        cursor.execute(sql, (pm.id, pm.cpu_usage, pm.ram_usage, log_time))


class VirtualMachine:
    """Represents a single Virtual Machine with its resource requirements."""
    def __init__(self, vm_id, cpu_request, ram_request):
        self.id = vm_id
        self.cpu_request = cpu_request  # in GHz
        self.ram_request = ram_request    # in GB

    def __repr__(self):
        return f"VM(id={self.id}, cpu={self.cpu_request}GHz, ram={self.ram_request}GB)"

class PhysicalMachine:
    """Represents a single Physical Machine with its capacity and current load."""
    def __init__(self, pm_id, cpu_capacity, ram_capacity):
        self.id = pm_id
        self.cpu_capacity = cpu_capacity  # in GHz
        self.ram_capacity = ram_capacity    # in GB
        self.cpu_usage = 0.0
        self.ram_usage = 0.0
        self.hosted_vms = []

    # --- METHOD ADDED HERE ---
    def is_active(self):
        """A PM is active if it is hosting at least one VM."""
        return len(self.hosted_vms) > 0
    # -------------------------

    def can_host(self, vm):
        """Checks if the PM has enough resources to host the VM."""
        has_cpu = (self.cpu_usage + vm.cpu_request) <= self.cpu_capacity
        has_ram = (self.ram_usage + vm.ram_request) <= self.ram_capacity
        return has_cpu and has_ram

    def place_vm(self, vm):
        """Places a VM on this machine and updates resource usage."""
        if self.can_host(vm):
            self.cpu_usage += vm.cpu_request
            self.ram_usage += vm.ram_request
            self.hosted_vms.append(vm)
            return True
        return False

    def __repr__(self):
        return (f"PM(id={self.id}, "
                f"cpu_usage={self.cpu_usage:.2f}/{self.cpu_capacity}GHz, "
                f"ram_usage={self.ram_usage:.2f}/{self.ram_capacity}GB, "
                f"vms_hosted={len(self.hosted_vms)})")

# --- Placement Algorithm ---
def first_fit_placement(vm_to_place, physical_machines):
    """
    Places a VM on the first available Physical Machine.
    This is our simple, baseline algorithm.
    """
    for pm in physical_machines:
        if pm.place_vm(vm_to_place):
            print(f"Placed {vm_to_place} on {pm}")
            return True
    print(f"Placement FAILED for {vm_to_place}. No suitable PM found.")
    return False

# --- Main Simulation ---
if __name__ == "__main__":
    print("--- Starting Data Generation Simulation (Phase 2) ---")

    # Establish database connection
    conn = connect_to_db()
    if not conn:
        exit() # Exit if connection failed
    
    # A cursor allows us to execute SQL commands
    cursor = conn.cursor()

    # Define our Data Center hardware
    pm_list = [
        PhysicalMachine(pm_id=1, cpu_capacity=24.0, ram_capacity=128),
        PhysicalMachine(pm_id=2, cpu_capacity=24.0, ram_capacity=128),
        PhysicalMachine(pm_id=3, cpu_capacity=32.0, ram_capacity=256),
    ]

    # Define the incoming workload
    vm_requests = [
        VirtualMachine(vm_id=101, cpu_request=4.0, ram_request=16),
        VirtualMachine(vm_id=102, cpu_request=8.0, ram_request=32),
        VirtualMachine(vm_id=103, cpu_request=4.0, ram_request=16),
        VirtualMachine(vm_id=104, cpu_request=12.0, ram_request=64),
        VirtualMachine(vm_id=105, cpu_request=8.0, ram_request=32),
        VirtualMachine(vm_id=106, cpu_request=16.0, ram_request=64),
    ]

    print("\nProcessing VM placement requests and logging to database...")
    for vm in vm_requests:
        first_fit_placement(vm, pm_list)
        # After each placement, log the state of ALL physical machines
        log_pm_usage(cursor, pm_list)
    
    # Commit all the changes to the database
    conn.commit()
    print("\nAll changes have been committed to the database.")

    # Close the cursor and connection
    cursor.close()
    conn.close()

    print("\n--- Final Data Center State ---")
    for pm in pm_list:
        print(pm)
        if pm.hosted_vms:
            print(f"  └─ Hosted VMs: {[v.id for v in pm.hosted_vms]}")