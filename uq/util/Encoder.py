"""
Custom YAML Encoder for EasyVVUQ
Adapted from festim_niuq for OpenMC models.
"""
import os
import yaml
import math

from .seeding import derive_run_seeds, run_index_from_dir


class YAMLEncoder:
    """
    Custom encoder for YAML configuration files.

    This encoder reads a YAML template file and replaces specified parameters
    with values from the EasyVVUQ campaign.
    """

    def __init__(self, template_fname, target_filename="config.yaml", delimiter="$"):
        """
        Initialize the YAML encoder.

        Parameters:
        -----------
        template_fname : str
            Path to the YAML template file
        target_filename : str
            Name of the output YAML file to be created
        delimiter : str
            Delimiter used in template for parameter substitution
        """
        self.template_fname = template_fname
        self.target_filename = target_filename
        self.delimiter = delimiter

        if not os.path.exists(template_fname):
            raise FileNotFoundError(f"Template file not found: {template_fname}")

    def encode(self, params=None, target_dir="./"):
        """
        Encode the parameters into a YAML file.

        Parameters:
        -----------
        params : dict
            Dictionary of parameters to substitute in the template
        target_dir : str
            Directory where the output file should be created
        """
        if params is None:
            params = {}

        with open(self.template_fname, 'r') as f:
            template_content = f.read()

        for param_name, param_value in params.items():
            placeholder = f"{self.delimiter}{param_name}{self.delimiter}"
            template_content = template_content.replace(placeholder, str(param_value))

        target_path = os.path.join(target_dir, self.target_filename)
        with open(target_path, 'w') as f:
            f.write(template_content)

        print(f"YAML file created: {target_path}")

        try:
            with open(target_path, 'r') as f:
                yaml.safe_load(f)
            print("✓ Generated YAML file is valid")
        except yaml.YAMLError as e:
            print(f"⚠ Warning: Generated YAML may be invalid: {e}")

    def get_restart_dict(self):
        """Return restart dictionary for EasyVVUQ."""
        return {
            "template_fname": self.template_fname,
            "target_filename": self.target_filename,
            "delimiter": self.delimiter,
        }

    @staticmethod
    def deserialize(serialized_encoder):
        """Deserialize the encoder from a dictionary."""
        return YAMLEncoder(
            template_fname=serialized_encoder["template_fname"],
            target_filename=serialized_encoder["target_filename"],
            delimiter=serialized_encoder["delimiter"],
        )


class AdvancedYAMLEncoder(YAMLEncoder):
    """
    Advanced YAML encoder that can handle nested parameters and type conversion.
    """

    def __init__(self, template_fname, target_filename="config.yaml",
                 parameter_map=None, type_conversions=None, fixed_parameters=None,
                 master_seed=None):
        """
        Initialize the advanced YAML encoder.

        Parameters:
        -----------
        template_fname : str
            Path to the YAML template file
        target_filename : str
            Name of the output YAML file
        parameter_map : dict
            Mapping of parameter names to YAML paths (e.g., {"enrichment": "materials.fuel.enrichment.mean"})
        type_conversions : dict
            Type conversions for parameters (e.g., {"enrichment": float})
        fixed_parameters : dict
            Parameters that are fixed for every run (not varied by EasyVVUQ)
        master_seed : int or None
            When given, every run gets its own ``simulation.seed`` (OpenMC) and
            ``geometry.pebble_seed`` (pebble packing), derived from
            ``master_seed`` and the run index (see ``util/seeding.py``).
        """
        self.master_seed = None if master_seed is None else int(master_seed)
        self.template_fname = template_fname
        self.target_filename = target_filename
        self.parameter_map = parameter_map or {}
        self.type_conversions = type_conversions or {}
        self.fixed_parameters = fixed_parameters or {}

        if not os.path.exists(template_fname):
            raise FileNotFoundError(f"Template file not found: {template_fname}")

    def encode(self, params=None, target_dir="./"):
        """
        Encode parameters into YAML file with advanced features.
        """
        if params is None:
            params = {}

        with open(self.template_fname, 'r') as f:
            config = yaml.safe_load(f)

        for param_name, param_value in params.items():
            print(f" >> Encoding parameter '{param_name}' with value '{param_value}'")
            if param_name in self.type_conversions:
                param_value = self.type_conversions[param_name](param_value)

            if param_name in self.parameter_map:
                yaml_path = self.parameter_map[param_name]
                self._set_nested_value(config, yaml_path, param_value)
            else:
                self._update_config_recursive(config, param_name, param_value)

        if self.fixed_parameters:
            self._update_fixed_parameters(config)

        if self.master_seed is not None:
            run_index = run_index_from_dir(target_dir)
            openmc_seed, pebble_seed = derive_run_seeds(self.master_seed, run_index)
            config.setdefault('simulation', {})
            config.setdefault('geometry', {})
            config['simulation']['seed'] = openmc_seed
            config['simulation']['master_seed'] = self.master_seed
            config['simulation']['run_index'] = run_index
            config['geometry']['pebble_seed'] = pebble_seed
            print(f" >> Run {run_index}: openmc_seed={openmc_seed}, "
                  f"pebble_seed={pebble_seed} (master_seed={self.master_seed})")

        target_path = os.path.join(target_dir, self.target_filename)
        with open(target_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)

        print(f"Advanced YAML file created: {target_path}")

    def _set_nested_value(self, config, path, value):
        """Set a nested value in the configuration using dot notation."""
        if not isinstance(path, str):
            raise ValueError("Path must be a string in dot notation.")
        if not path:
            raise ValueError("Path cannot be empty.")
        keys = path.split('.')
        current = config

        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
            if isinstance(current, list):
                current = current[0]

        current[keys[-1]] = value

        if isinstance(value, float) and not math.isclose(current[keys[-1]], value):
            raise ValueError(
                f"Failed to set value at {path}. Expected {value}, got {current[keys[-1]]}"
            )

    def _update_config_recursive(self, config, param_name, param_value):
        """Recursively search and update parameter in config."""
        if isinstance(config, dict):
            for key, value in config.items():
                if key == param_name:
                    config[key] = param_value
                    return True
                elif isinstance(value, dict):
                    if self._update_config_recursive(value, param_name, param_value):
                        return True
        return False

    def _update_fixed_parameters(self, config):
        """Update fixed parameters in the configuration."""
        for key, value in self.fixed_parameters.items():
            if key in self.type_conversions:
                value = self.type_conversions[key](value)
            if key in self.parameter_map:
                yaml_path = self.parameter_map[key]
                self._set_nested_value(config, yaml_path, value)
            else:
                self._update_config_recursive(config, key, value)

    def get_restart_dict(self):
        """Return restart dictionary for EasyVVUQ."""
        return {
            "template_fname": self.template_fname,
            "target_filename": self.target_filename,
            "parameter_map": self.parameter_map,
            "type_conversions": self.type_conversions,
            "master_seed": self.master_seed,
        }

    @staticmethod
    def deserialize(serialized_encoder):
        """Deserialize the encoder from a dictionary."""
        return AdvancedYAMLEncoder(
            template_fname=serialized_encoder["template_fname"],
            target_filename=serialized_encoder["target_filename"],
            parameter_map=serialized_encoder.get("parameter_map"),
            type_conversions=serialized_encoder.get("type_conversions"),
            master_seed=serialized_encoder.get("master_seed"),
        )


def create_yaml_encoder(template_file, output_file="config.yaml",
                        advanced=False, **kwargs):
    """
    Create a YAML encoder with sensible defaults.

    Parameters:
    -----------
    template_file : str
        Path to template file
    output_file : str
        Output filename
    advanced : bool
        Whether to use advanced encoder
    **kwargs : dict
        Additional arguments for the encoder
    """
    if advanced:
        return AdvancedYAMLEncoder(template_file, output_file, **kwargs)
    else:
        return YAMLEncoder(template_file, output_file, **kwargs)
