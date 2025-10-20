# Project Structure

```
openai-llm-fine-tuning/
│
├── 📁 src/                          # Main source code
│   ├── 📁 fine_tuning/              # Fine-tuning implementations
│   │   ├── supervised.py            # Supervised fine-tuning
│   │   ├── vision.py                # Vision fine-tuning
│   │   └── preference.py            # Preference-based tuning
│   │
│   ├── 📁 data/                     # Data processing utilities
│   │   ├── data_processor.py        # Data preparation & conversion
│   │   └── validators.py            # Data validation
│   │
│   ├── 📁 deployment/               # Deployment & serving
│   │   ├── api.py                   # FastAPI application
│   │   └── model_loader.py          # Model loading utilities
│   │
│   └── 📁 utils/                    # Utility modules
│       ├── config.py                # Configuration management
│       └── monitoring.py            # Job monitoring & cost estimation
│
├── 📁 notebooks/                    # Interactive tutorials
│   ├── 01_supervised_fine_tuning.ipynb
│   ├── 02_vision_fine_tuning.ipynb
│   ├── 03_preference_tuning.ipynb
│   ├── 04_deployment_demo.ipynb
│   └── README.md
│
├── 📁 data/                         # Data directory
│   ├── 📁 examples/                 # Example datasets
│   │   ├── customer_support.jsonl
│   │   ├── code_assistant.jsonl
│   │   └── README.md
│   ├── 📁 raw/                      # Raw input data
│   └── 📁 processed/                # Processed training data
│
├── 📁 docker/                       # Docker configuration
│   ├── Dockerfile                   # Production image
│   ├── Dockerfile.notebook          # Jupyter environment
│   ├── docker-compose.yml           # Orchestration
│   ├── nginx.conf                   # Reverse proxy config
│   └── README.md
│
├── 📁 tests/                        # Test suite
│   ├── test_data_processor.py
│   ├── test_validators.py
│   ├── conftest.py
│   └── __init__.py
│
├── 📁 .github/                      # GitHub configuration
│   ├── 📁 workflows/                # CI/CD workflows
│   │   ├── ci.yml                   # Main CI pipeline
│   │   ├── docker-publish.yml       # Docker publishing
│   │   └── docs.yml                 # Documentation checks
│   ├── 📁 ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── pull_request_template.md
│
├── 📁 models/                       # Fine-tuned models (gitignored)
├── 📁 logs/                         # Application logs (gitignored)
│
├── 📄 README.md                     # Main documentation
├── 📄 GETTING_STARTED.md            # Quick start guide
├── 📄 CONTRIBUTING.md               # Contribution guidelines
├── 📄 CHANGELOG.md                  # Version history
├── 📄 LICENSE                       # MIT License
│
├── 📄 requirements.txt              # Python dependencies
├── 📄 setup.py                      # Package setup
├── 📄 pyproject.toml                # Project metadata & config
│
├── 📄 .env.example                  # Environment template
├── 📄 .gitignore                    # Git ignore rules
└── 📄 .dockerignore                 # Docker ignore rules
```

## Directory Purposes

### `/src` - Source Code
The core Python package containing all implementation code.

**Key Modules:**
- `fine_tuning/`: Fine-tuning implementations for different approaches
- `data/`: Data processing, validation, and preparation utilities
- `deployment/`: API server and model serving infrastructure
- `utils/`: Cross-cutting concerns (config, monitoring, costs)

### `/notebooks` - Interactive Tutorials
Jupyter notebooks providing step-by-step tutorials for each fine-tuning approach.

**Notebooks:**
1. Supervised fine-tuning basics
2. Vision fine-tuning with images
3. Preference-based alignment
4. Production deployment

### `/data` - Training Data
Storage for datasets at various processing stages.

**Subdirectories:**
- `examples/`: Pre-built example datasets
- `raw/`: Your unprocessed input data
- `processed/`: Validated, formatted training files

### `/docker` - Containerization
Complete Docker setup for local development and production deployment.

**Includes:**
- Production API server image
- Jupyter notebook environment
- Docker Compose orchestration
- Nginx reverse proxy

### `/tests` - Test Suite
Comprehensive test coverage using pytest.

**Test Files:**
- Data processing tests
- Validation tests
- API tests (coming soon)
- Integration tests (coming soon)

### `/.github` - GitHub Configuration
Automated workflows and templates for collaboration.

**Features:**
- CI/CD pipelines
- Automated testing
- Docker image publishing
- Issue templates
- PR templates

## Key Files

### Configuration
- `.env.example`: Template for environment variables
- `pyproject.toml`: Project metadata and tool configuration
- `requirements.txt`: Python package dependencies

### Documentation
- `README.md`: Project overview and quick start
- `GETTING_STARTED.md`: Detailed beginner's guide
- `CONTRIBUTING.md`: How to contribute
- `CHANGELOG.md`: Version history

### Python Package
- `setup.py`: Package installation configuration
- `src/__init__.py`: Package initialization

## Usage by Role

### Data Scientist / ML Engineer
Start here:
1. `/notebooks` - Interactive tutorials
2. `/src/fine_tuning` - Implementation code
3. `/data/examples` - Sample datasets

### DevOps / Platform Engineer
Start here:
1. `/docker` - Containerization
2. `/src/deployment` - API server
3. `/.github/workflows` - CI/CD

### Software Developer
Start here:
1. `/src` - Source code
2. `/tests` - Test suite
3. `CONTRIBUTING.md` - Development guide

### Product Manager / Business
Start here:
1. `README.md` - Project overview
2. `GETTING_STARTED.md` - Quick tutorial
3. `/notebooks` - Interactive demos

## Development Workflow

```
1. Clone repo
2. Install dependencies (requirements.txt)
3. Configure environment (.env)
4. Explore notebooks (/notebooks)
5. Prepare data (/data)
6. Run fine-tuning (/src/fine_tuning)
7. Test locally (/src/deployment)
8. Containerize (docker/)
9. Deploy to production
```

## File Conventions

### Python Files
- Snake case: `data_processor.py`
- Descriptive names
- One module = one purpose

### Documentation
- Markdown format
- ALL_CAPS for special files
- README in each directory

### Data Files
- `.jsonl` for training data
- `.json` for configuration
- `.csv` for tabular data

### Docker
- `Dockerfile` for images
- `docker-compose.yml` for orchestration
- `.dockerignore` for exclusions

## Growing the Project

### Adding New Features
1. Create module in `/src`
2. Add tests in `/tests`
3. Create notebook in `/notebooks`
4. Update `README.md`

### Adding New Models
1. Create class in `/src/fine_tuning`
2. Add example data in `/data/examples`
3. Create tutorial notebook
4. Update documentation

### Adding New Utilities
1. Add to `/src/utils`
2. Write unit tests
3. Update relevant notebooks
4. Document in docstrings
